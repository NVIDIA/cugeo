// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.h>
#include <assert.h>
#include <stdbool.h>
#include <string.h>

#ifdef CUGEO_MASK_CUDA
#include <cuda_runtime_api.h>
#include <stdint.h>
#endif

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  cugeo_raster_error error = {0}; error.abi_size = sizeof(error);
  cugeo_raster_write_band_metadata_v1 band = {0};
  band.abi_size = sizeof(band); band.color_interpretation = CUGEO_RASTER_COLOR_GRAY;
  cugeo_raster_raster_write_profile_v1 profile = {0};
  profile.abi_size = sizeof(profile); profile.driver = CUGEO_RASTER_WRITE_DRIVER_GEOTIFF;
  profile.sample_type = CUGEO_RASTER_SAMPLE_UINT8;
  profile.width = 37; profile.height = 19; profile.band_count = 1;
  profile.band_metadata = &band; profile.nodata_status = CUGEO_RASTER_METADATA_PRESENT;
  profile.compression = CUGEO_RASTER_COMPRESSION_NONE;
  profile.block_layout = CUGEO_RASTER_BLOCK_LAYOUT_STRIPS; profile.rows_per_strip = 4;
  cugeo_raster_writer_session_options options = {0}; options.abi_size = sizeof(options);
  cugeo_raster_writer_session *writer = NULL;
  assert(cugeo_raster_writer_session_create(argv[1], &profile, NULL, 0, &options, &writer, &error) == 0);
  uint8_t pixels[703]; bool valid[703];
  for (size_t i = 0; i < 703; ++i) { pixels[i] = (uint8_t)((i % 37) * 3 + (i / 37) * 7); valid[i] = i % 3 != 0; }
  cugeo_raster_native_raster_v1 source = {0};
  source.abi_size = sizeof(source); source.sample_type = CUGEO_RASTER_SAMPLE_UINT8;
  source.residency = CUGEO_RASTER_RESIDENCY_HOST; source.data = pixels;
  source.extent_bytes = sizeof(pixels); source.width = 37; source.height = 19; source.bands = 1;
  source.row_stride_bytes = 37; source.pixel_stride_bytes = 1; source.band_stride_bytes = 1;
  assert(cugeo_raster_writer_session_write(writer, &source, sizeof(pixels), 0, &error) == 0);
  uint8_t per_band[1406] = {0};
  source.data = per_band; source.extent_bytes = sizeof(per_band);
  source.bands = 2; source.band_stride_bytes = 703;
  if (cugeo_raster_writer_session_write_mask(writer, &source, sizeof(per_band), NULL, 0, &error) != CUGEO_RASTER_UNSUPPORTED) return 3;
  source.bands = 1; source.band_stride_bytes = 1;
  source.data = valid; source.extent_bytes = sizeof(valid);
  cugeo_raster_read_geometry_request rejected = {0}; rejected.abi_size = sizeof(rejected);
  rejected.image_width = 37; rejected.image_height = 19;
  const double windows[][4] = {{-1, 0, 37, 19}, {0.5, 0, 36, 19}, {0, 0, 0, 19}, {0, 0, 38, 19}};
  const uint32_t statuses[] = {1, 2, 2, 1};
  for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); ++i) {
    memcpy(rejected.window, windows[i], sizeof(rejected.window));
    assert(cugeo_raster_writer_session_preflight_window(writer, &rejected, &error) == statuses[i]);
    assert(cugeo_raster_writer_session_write_mask(writer, &source, sizeof(valid), &rejected, 0, &error) == statuses[i]);
  }
  rejected.window[0] = 0; rejected.window[1] = 0; rejected.window[2] = 37; rejected.window[3] = 19;
  rejected.fill_value = 1;
  assert(cugeo_raster_writer_session_preflight_window(writer, &rejected, &error) == 1);
  assert(cugeo_raster_writer_session_write_mask(writer, &source, sizeof(valid), &rejected, 0, &error) == 1);
  rejected.fill_value = 0; rejected.output_width = 37; rejected.output_height = 19;
  assert(cugeo_raster_writer_session_preflight_window(writer, &rejected, &error) == 2);
  assert(cugeo_raster_writer_session_write_mask(writer, &source, sizeof(valid), &rejected, 0, &error) == 2);
#ifdef CUGEO_MASK_CUDA
  cudaStream_t stream;
  void *device = NULL;
  assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  assert(cudaMalloc(&device, 8192) == cudaSuccess);
  assert(cudaMemsetAsync(device, 93, 8192, stream) == cudaSuccess);
  assert(cudaMemcpyAsync(device, valid, sizeof(valid), cudaMemcpyHostToDevice, stream) == cudaSuccess);
  source.data = device; source.residency = CUGEO_RASTER_RESIDENCY_CUDA_DEVICE;
  assert(cugeo_raster_writer_session_write_mask(writer, &source, 8192, NULL, (uintptr_t)stream, &error) == 0);
  assert(cudaMemsetAsync(device, 0, sizeof(valid), stream) == cudaSuccess);
  uint8_t canary[8192];
  assert(cudaMemcpyAsync(canary, device, sizeof(canary), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  assert(cudaStreamSynchronize(stream) == cudaSuccess);
  for (size_t i = sizeof(valid); i < sizeof(canary); ++i) assert(canary[i] == 93);
  assert(cudaFree(device) == cudaSuccess);
  assert(cudaStreamDestroy(stream) == cudaSuccess);
  source.residency = CUGEO_RASTER_RESIDENCY_HOST;
#else
  assert(cugeo_raster_writer_session_write_mask(writer, &source, sizeof(valid), NULL, 0, &error) == 0);
#endif
  memset(valid, 0, sizeof(valid));
  uint8_t last = 255;
  source.data = &last; source.extent_bytes = 1; source.width = 1; source.height = 1; source.row_stride_bytes = 1;
  cugeo_raster_read_geometry_request window = {0}; window.abi_size = sizeof(window);
  window.image_width = 37; window.image_height = 19;
  window.window[0] = 36; window.window[1] = 18; window.window[2] = 1; window.window[3] = 1;
  assert(cugeo_raster_writer_session_preflight_window(writer, &window, &error) == CUGEO_RASTER_UNSUPPORTED);
  assert(cugeo_raster_writer_session_write_mask(writer, &source, 1, &window, 0, &error) == 0);
  assert(cugeo_raster_writer_session_close(writer, &error) == 0);
  assert(cugeo_raster_writer_session_close(writer, &error) == 0);
  cugeo_raster_raster_write_receipt_v1 receipt = {0}; receipt.abi_size = sizeof(receipt);
  uint32_t present = 0;
  assert(cugeo_raster_writer_session_get_receipt(writer, &receipt, &present, &error) == 0);
  assert(present && receipt.mask_payload_bytes && receipt.mask_chunk_count);
#ifdef CUGEO_MASK_CUDA
  // dataset-writer-contract.md: encoded-only transfer and completed mutation.
  assert(receipt.mask_device_to_host_bytes == 95);
  assert(receipt.mask_completion_host_waits > 0);
#else
  assert(receipt.mask_device_to_host_bytes == 0);
#endif
  assert(cugeo_raster_writer_session_write_mask(writer, &source, 1, &window, 0, &error) == CUGEO_RASTER_INVALID_ARGUMENT);
  cugeo_raster_writer_session_release(writer);
  return 0;
}
