// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.h>
#include <assert.h>
#include <math.h>
#include <string.h>
#include "../data/read_sampling/native.h"
#ifdef __cplusplus
#include <cugeo/raster/io.hpp>
#include <cugeo/raster/dataset.hpp>
#endif

int main(void) {
  cugeo_raster_read_geometry_request request = {0};
  cugeo_raster_read_geometry output = {0};
  cugeo_raster_error error = {0};
  request.abi_size = sizeof(request);
  output.abi_size = sizeof(output);
  error.abi_size = sizeof(error);
  request.window[0] = 0.75;
  request.window[1] = 0.25;
  request.window[2] = request.window[3] = 2.5;
  request.image_width = 5;
  request.image_height = 4;
  request.output_height = 2;
  request.output_width = 3;
  assert(cugeo_raster_normalize_read_geometry(&request, &output, &error) == 0);
  assert(output.output_height == 2 && output.output_width == 3);
  assert(output.has_source_map == 1);
  assert(output.destination_to_source[0] == 0.75);
  assert(fabs(output.destination_to_source[1] - 5.0 / 6.0) < 1e-12);
  assert(output.destination_to_source[3] == 0.25);
  assert(output.destination_to_source[5] == 1.25);
#ifdef __cplusplus
  const auto wrapped = cugeo::raster::io::normalize_read_geometry(request);
  assert(memcmp(wrapped.effective, output.effective, sizeof(output.effective)) == 0);
  assert(wrapped.output_width == 3 && wrapped.output_height == 2);
#endif
  request.window[0] = -2;
  request.window[1] = -1;
  request.window[2] = 4;
  request.window[3] = 3;
  request.output_width = request.output_height = 0;
  assert(cugeo_raster_normalize_read_geometry(&request, &output, &error) == 0);
  assert(output.effective[0] == 0 && output.effective[1] == 0);
  assert(output.effective[2] == 2 && output.effective[3] == 2);
  assert(output.output_width == 2 && output.output_height == 2);
  request.boundless = 1;
  assert(cugeo_raster_normalize_read_geometry(&request, &output, &error) == 0);
  assert(output.effective[0] == -2 && output.effective[1] == -1);
  assert(output.coverage[2] == 2 && output.coverage[3] == 2);
  assert(output.output_width == 4 && output.output_height == 3);
  request.window[2] = 0;
  assert(cugeo_raster_normalize_read_geometry(&request, &output, &error) == 0);
  assert(output.output_width == 0 && output.has_source_map == 0);
  request.reserved[0] = 1;
  assert(cugeo_raster_normalize_read_geometry(&request, &output, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  assert(output.has_source_map == 0);
  request.reserved[0] = 0;
  output.reserved0 = 1;
  assert(cugeo_raster_normalize_read_geometry(&request, &output, &error) == CUGEO_RASTER_INVALID_ARGUMENT);

  cugeo_raster_dataset *source = NULL;
  assert(cugeo_raster_dataset_open_v1(sampling_source, &source, &error) == 0);
  unsigned char pixels[6] = {197,197,197,197,197,197};
  cugeo_raster_native_raster_v1 raster = {0};
  raster.abi_size = sizeof(raster);
  raster.sample_type = CUGEO_RASTER_SAMPLE_UINT8;
  raster.residency = CUGEO_RASTER_RESIDENCY_HOST;
  raster.data = pixels;
  raster.extent_bytes = sizeof(pixels);
  raster.width = 1; raster.height = 3; raster.bands = 1;
  raster.row_stride_bytes = 2; raster.pixel_stride_bytes = 1; raster.band_stride_bytes = 1;
  memset(&request, 0, sizeof(request));
  request.abi_size = sizeof(request);
  memcpy(request.window, sampling_window, sizeof(sampling_window));
  request.image_width = 1; request.image_height = 3;
  request.output_width = 1; request.output_height = 3;
  request.boundless = 1; request.has_fill_value = 1; request.fill_value = 99;
  cugeo_raster_scalar_read_receipt receipt = {0};
  receipt.abi_size = sizeof(receipt);
  cugeo_raster_read_policy_v1 policy = {0};
  policy.abi_size = sizeof(policy);
  policy.backend = CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF;
  policy.allow_sub_batches = 1;
  policy.memory_budget_bytes = CUGEO_RASTER_READ_DEFAULT_MEMORY_BUDGET_BYTES;
  assert(cugeo_raster_dataset_read_window_host(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0,
                                              &raster, &policy, NULL, &receipt, &error) == 0);
  for (size_t i = 0; i < sizeof(sampling_expected); ++i) {
    assert(pixels[2*i] == sampling_expected[i]);
    assert(pixels[2*i+1] == 197);
  }
  assert(receipt.has_decode == 1 && receipt.sampling_executed == 1);
  assert(receipt.geometry.requested[1] == 1 && receipt.geometry.effective[3] == 5);
  receipt.reserved[0] = 1;
  assert(cugeo_raster_dataset_read_window_host(source, 0, &request, CUGEO_RASTER_NEAREST, NULL, 0,
                                              &raster, &policy, NULL, &receipt, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  cugeo_raster_dataset_release_v1(source);
#ifdef __cplusplus
  auto wrapped_source = cugeo::raster::dataset::open(sampling_source);
  auto view = cugeo::raster::raster_view<unsigned char>::packed_bip(pixels, sizeof(pixels), 1, 3, 1);
  auto wrapped_receipt = wrapped_source.read_window_into(0, request,
      cugeo::raster::interpolation::nearest, {}, view);
  assert(wrapped_receipt.has_decode == 1);
  assert(memcmp(pixels, sampling_expected, sizeof(sampling_expected)) == 0);
#endif
  return 0;
}
