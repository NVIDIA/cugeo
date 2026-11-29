// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Merge-tier host-only descriptor validation and optional CUDA feature stubs. */
#include <cugeo/raster/raster.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>

int main(void) {
  cugeo_raster_error error = {0};
  error.abi_size = sizeof(error);
  cugeo_raster_raster_source *source = NULL;
  assert(cugeo_raster_dataset_open_v1("tests/data/dataset_masks/all_valid.tif", &source, &error) == 0);
  cugeo_raster_read_geometry_request geometry = {0};
  geometry.abi_size = sizeof(geometry);
  geometry.image_width = 4; geometry.image_height = 4;
  geometry.window[2] = 4; geometry.window[3] = 4;
  cugeo_raster_mask_sample_spec spec = {0};
  spec.abi_size = sizeof(spec);
  cugeo_raster_mask_plan *plan = NULL;
  assert(cugeo_raster_dataset_prepare_mask_plan(source, 0, &geometry, CUGEO_RASTER_NEAREST, NULL, 0, 0, NULL, 1U << 20, &plan, &error) == 0);
  uint64_t original_band = 99;
  assert(cugeo_raster_mask_plan_sample_spec(plan, 0, 0, &original_band, &spec, &error) == 0);
  assert(original_band == 0);
  assert(spec.source.kind == CUGEO_RASTER_MASK_ALL_VALID);
  assert(spec.grid.width == 4 && spec.grid.height == 4 && spec.grid.has_source == 1);
  assert(spec.grid.source_window.width == 4 && spec.grid.source_window.height == 4);
  assert(spec.grid.scale[0] == 1 && spec.grid.scale[1] == 1);
  assert(spec.sampling.image_width == 4 && spec.sampling.image_height == 4);
  assert(spec.sampling.output_width == 4 && spec.sampling.output_height == 4);
  assert(spec.sampling.destination_origin[0] == 0 && spec.sampling.destination_origin[1] == 0);
  assert(spec.sampling.destination_to_source[1] == 1 && spec.sampling.destination_to_source[5] == 1);
  assert(spec.sampling.physical_bounds[2] == 4 && spec.sampling.physical_bounds[3] == 4);
  cugeo_raster_mask_plan *bad_plan = NULL;
  assert(cugeo_raster_dataset_prepare_mask_plan(source, 0, &geometry, CUGEO_RASTER_BILINEAR, NULL, 0, 0, NULL, 1U << 20, &bad_plan, &error) == CUGEO_RASTER_UNSUPPORTED);
  assert(bad_plan == NULL);
  assert(cugeo_raster_mask_plan_sample_spec(plan, 0, 0, &original_band, &spec, &error) == 0);
  cugeo_raster_mask_plan_info plan_info = {0}; plan_info.abi_size = sizeof(plan_info);
  assert(cugeo_raster_mask_plan_info_get(plan, &plan_info, &error) == 0);
  assert(plan_info.selection_count == 2 && plan_info.presentation == CUGEO_RASTER_MASK_BANDS);
  const size_t exact_plan_bytes = plan_info.retained_host_bytes;
  assert(exact_plan_bytes > 0);
  assert(cugeo_raster_mask_plan_close(&plan, &error) == 0 && plan == NULL);
  assert(cugeo_raster_dataset_prepare_mask_plan(source, 0, &geometry, CUGEO_RASTER_NEAREST, NULL, 0, 0, NULL, exact_plan_bytes - 1, &plan, &error) == CUGEO_RASTER_RESOURCE_LIMIT);
  assert(plan == NULL);
  assert(cugeo_raster_dataset_prepare_mask_plan(source, 0, &geometry, CUGEO_RASTER_NEAREST, NULL, 0, 0, NULL, exact_plan_bytes, &plan, &error) == 0);
  original_band = 99;
  assert(cugeo_raster_mask_plan_sample_spec(plan, 2, 0, &original_band, &spec, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(original_band == 0 && spec.source.kind == 0 && spec.grid.width == 0);
  assert(cugeo_raster_mask_plan_close(&plan, &error) == 0 && plan == NULL);
  assert(cugeo_raster_mask_plan_close(&plan, &error) == 0);
  assert(cugeo_raster_mask_plan_sample_spec(plan, 0, 0, &original_band, &spec, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(cugeo_raster_dataset_prepare_mask_plan(source, 0, &geometry, CUGEO_RASTER_NEAREST, NULL, 0, 0, NULL, exact_plan_bytes, &plan, &error) == 0);
  assert(cugeo_raster_mask_plan_sample_spec(plan, 0, 0, &original_band, &spec, &error) == 0);
  assert(cugeo_raster_mask_plan_close(&plan, &error) == 0);
  cugeo_raster_mask_cuda_options options = {0};
  options.abi_size = sizeof(options); options.context = 1;
  options.memory_budget_bytes = 1U << 20;
  cugeo_raster_mask_cuda_execution *execution = NULL;
  spec.source.kind = UINT32_MAX;
  assert(cugeo_raster_mask_cuda_sample(&spec, NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(execution == NULL);
  spec.source.kind = CUGEO_RASTER_MASK_ALL_VALID;
  spec.grid.flags = 1;
  assert(cugeo_raster_mask_cuda_sample(&spec, NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  spec.grid.flags = 0;
  spec.sampling.has_source = 2;
  assert(cugeo_raster_mask_cuda_sample(&spec, NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  spec.sampling.has_source = 1;
  spec.sampling.abi_size -= (uint32_t)sizeof(spec.sampling.destination_origin);
  assert(cugeo_raster_mask_cuda_sample(&spec, NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(execution == NULL);
  spec.sampling.abi_size = sizeof(spec.sampling);
  assert(cugeo_raster_mask_cuda_unpack(NULL, 8, 1, NULL, &options, &execution, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  options.retained_device_bytes = options.memory_budget_bytes + 1;
  assert(cugeo_raster_mask_cuda_any_valid(NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_RESOURCE_LIMIT);
  options.retained_device_bytes = 0;
  cugeo_raster_mask_pixel_finish_spec finish = {0};
  finish.abi_size = sizeof(finish);
  finish.mode = 3;
  assert(cugeo_raster_mask_cuda_finish_pixels(&finish, NULL, NULL, NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(execution == NULL);
  finish.mode = 0;
  finish.index_count = 1;
  assert(cugeo_raster_mask_cuda_finish_pixels(&finish, NULL, NULL, NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  finish.index_count = 0;
  const uint8_t *encoded = (const uint8_t *)(uintptr_t)1;
  size_t encoded_bytes = 1;
  assert(cugeo_raster_mask_cuda_packed_bytes(NULL, &encoded, &encoded_bytes, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(encoded == NULL && encoded_bytes == 0);
  assert(cugeo_raster_mask_cuda_download_packed(NULL, NULL, NULL, 0, 0, 0, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  int complete = 1;
  assert(cugeo_raster_mask_cuda_query(NULL, &complete, &error) == CUGEO_RASTER_INVALID_ARGUMENT && complete == 0);
  assert(cugeo_raster_mask_cuda_wait(NULL, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(cugeo_raster_mask_cuda_close(&execution, &error) == 0 && execution == NULL);
  cugeo_raster_mask_cuda_release(NULL);
  /* No device pointer is dereferenced by the dependency-light stub build. */
  const cugeo_raster_error_code admission = cugeo_raster_dataset_masks_cuda_admit(source, 0, &geometry, CUGEO_RASTER_NEAREST, NULL, 0, 1, NULL, 1U << 20, &error);
  assert(admission == CUGEO_RASTER_SUCCESS || admission == CUGEO_RASTER_CUDA_UNAVAILABLE);
  size_t control_bytes = 99;
  assert(cugeo_raster_mask_storage_resource_host_bytes(0, &control_bytes, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(control_bytes == 0);
  if (admission == CUGEO_RASTER_CUDA_UNAVAILABLE) {
    control_bytes = 99;
    assert(cugeo_raster_mask_storage_resource_host_bytes(1, &control_bytes, &error) == CUGEO_RASTER_UNSUPPORTED);
    assert(control_bytes == 0);
    assert(cugeo_raster_mask_cuda_pack(NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_CUDA_UNAVAILABLE);
    assert(cugeo_raster_mask_cuda_finish_pixels(&finish, NULL, NULL, NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_CUDA_UNAVAILABLE);
    assert(cugeo_raster_mask_cuda_sample(&spec, NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_CUDA_UNAVAILABLE);
    assert(cugeo_raster_mask_cuda_any_valid(NULL, NULL, &options, &execution, &error) == CUGEO_RASTER_CUDA_UNAVAILABLE);
    assert(cugeo_raster_mask_cuda_unpack(NULL, 0, 1, NULL, &options, &execution, &error) == CUGEO_RASTER_CUDA_UNAVAILABLE);
  }
  geometry.window[0] = .25;
  assert(cugeo_raster_dataset_masks_cuda_admit(source, 0, &geometry, CUGEO_RASTER_NEAREST, NULL, 0, 1, NULL, 1U << 20, &error) == CUGEO_RASTER_UNSUPPORTED);
  geometry.window[0] = 0;
  const uint32_t selected[] = {2, 1, 2};
  assert(cugeo_raster_dataset_prepare_mask_plan(source, 0, &geometry, CUGEO_RASTER_NEAREST, selected, 3, 0, NULL, 1U << 20, &plan, &error) == 0);
  cugeo_raster_dataset_release_v1(source);
  source = NULL;
  for (size_t i = 0; i < 3; ++i) {
    assert(cugeo_raster_mask_plan_sample_spec(plan, i, 0, &original_band, &spec, &error) == 0);
    assert(original_band == selected[i] - 1 && spec.source.kind == CUGEO_RASTER_MASK_ALL_VALID);
    assert(spec.grid.width == 4 && spec.sampling.output_width == 4);
  }
  assert(cugeo_raster_mask_plan_close(&plan, &error) == 0 && plan == NULL);
  return 0;
}
