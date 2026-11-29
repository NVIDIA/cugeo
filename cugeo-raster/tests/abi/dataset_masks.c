// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "../data/dataset_masks/native.h"
#ifdef __cplusplus
#include <cugeo/raster/dataset.hpp>
#endif

int main(void) {
  cugeo_raster_error error = {0};
  error.abi_size = sizeof(error);
  for (size_t i = 0; i < sizeof(dataset_mask_cases)/sizeof(dataset_mask_cases[0]); ++i) {
    const struct dataset_mask_case *test = &dataset_mask_cases[i];
    cugeo_raster_raster_source *source = NULL;
    assert(cugeo_raster_dataset_open_v1(test->path, &source, &error) == 0);
    for (size_t band = 0; band < test->bands; ++band) {
      cugeo_raster_mask_source info = {0};
      info.abi_size = sizeof(info);
      assert(cugeo_raster_dataset_mask_source(source, 0, band, &info, &error) == 0);
      assert(info.mask_flags == test->flags[band]);
    }
    cugeo_raster_read_geometry_request request = {0};
    request.abi_size = sizeof(request);
    request.image_width = test->width;
    request.image_height = test->height;
    request.window[2] = (double)test->width;
    request.window[3] = (double)test->height;
    cugeo_raster_read_policy_v1 policy = {0};
    policy.abi_size = sizeof(policy);
    policy.backend = CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF;
    policy.memory_budget_bytes = 1U << 26;
    policy.allow_sub_batches = 1;
    size_t length = test->bands * test->height * test->width;
    uint8_t *bytes = (uint8_t *)malloc(length);
    assert(bytes != NULL);
    cugeo_raster_native_raster_v1 output = {0};
    output.abi_size = sizeof(output);
    output.sample_type = CUGEO_RASTER_SAMPLE_UINT8;
    output.residency = CUGEO_RASTER_RESIDENCY_HOST;
    output.data = bytes;
    output.extent_bytes = length;
    output.width = test->width;
    output.height = test->height;
    output.bands = test->bands;
    output.row_stride_bytes = test->width;
    output.pixel_stride_bytes = 1;
    output.band_stride_bytes = test->height * test->width;
    memset(bytes, 93, length);
    assert(cugeo_raster_dataset_masks_host_admit(NULL, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 0, &output, &policy, NULL, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
    assert(cugeo_raster_dataset_masks_host_admit(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 2, &output, &policy, NULL, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
    policy.memory_budget_bytes = 1;
    assert(cugeo_raster_dataset_masks_host_admit(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 0, &output, &policy, NULL, &error) == CUGEO_RASTER_RESOURCE_LIMIT);
    assert(cugeo_raster_dataset_read_masks_host(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 0, &output, &policy, NULL, &error) == CUGEO_RASTER_RESOURCE_LIMIT);
    assert(error.code == CUGEO_RASTER_RESOURCE_LIMIT);
    policy.memory_budget_bytes = 1U << 26;
    output.extent_bytes = length - 1;
    assert(cugeo_raster_dataset_masks_host_admit(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 0, &output, &policy, NULL, &error) == CUGEO_RASTER_BUFFER_ERROR);
    assert(cugeo_raster_dataset_read_masks_host(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 0, &output, &policy, NULL, &error) == CUGEO_RASTER_BUFFER_ERROR);
    assert(error.code == CUGEO_RASTER_BUFFER_ERROR);
    output.extent_bytes = length;
    for (size_t sample = 0; sample < length; ++sample) assert(bytes[sample] == 93);
    assert(cugeo_raster_dataset_masks_host_admit(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 0, &output, &policy, NULL, &error) == 0);
    for (size_t sample = 0; sample < length; ++sample) assert(bytes[sample] == 93);
    assert(cugeo_raster_dataset_read_masks_host(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 0, &output, &policy, NULL, &error) == 0);
    assert(memcmp(bytes, test->masks, length) == 0);
    output.bands = 1;
    assert(cugeo_raster_dataset_masks_host_admit(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 1, &output, &policy, NULL, &error) == 0);
    assert(cugeo_raster_dataset_read_masks_host(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0, 1, &output, &policy, NULL, &error) == 0);
    assert(memcmp(bytes, test->dataset, test->height * test->width) == 0);
    memset(bytes, 93, length);
    assert(cugeo_raster_dataset_masks_host_admit(source, 0, &request, CUGEO_RASTER_BILINEAR, NULL, 0, 1, &output, &policy, NULL, &error) == CUGEO_RASTER_UNSUPPORTED);
    assert(cugeo_raster_dataset_read_masks_host(source, 0, &request, CUGEO_RASTER_BILINEAR, NULL, 0, 1, &output, &policy, NULL, &error) == CUGEO_RASTER_UNSUPPORTED);
    for (size_t sample = 0; sample < length; ++sample) assert(bytes[sample] == 93);
#ifdef __cplusplus
    auto wrapped = cugeo::raster::dataset::open(test->path);
    const auto info = wrapped.mask_source(0, 0);
    assert(info.mask_flags == test->flags[0]);
    auto view = cugeo::raster::raster_view<std::uint8_t>::packed_bip(bytes, length, test->width, test->height, 1);
    wrapped.dataset_mask_into(0, request, view);
    assert(memcmp(bytes, test->dataset, test->height * test->width) == 0);
#endif
    free(bytes);
    cugeo_raster_dataset_release_v1(source);
  }
  return 0;
}
