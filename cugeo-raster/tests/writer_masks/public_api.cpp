// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/read.hpp>
#include <array>
#include <cassert>

#ifdef CUGEO_MASK_CUDA
#include <cuda_runtime_api.h>
#include <stdint.h>
#endif

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  namespace cr = cugeo::raster;
  cr::write_band_metadata band{};
  band.abi_size = sizeof(band); band.color_interpretation = CUGEO_RASTER_COLOR_GRAY;
  cr::raster_write_profile profile{};
  profile.abi_size = sizeof(profile); profile.driver = CUGEO_RASTER_WRITE_DRIVER_GEOTIFF;
  profile.sample_type = CUGEO_RASTER_SAMPLE_UINT8;
  profile.width = 37; profile.height = 19; profile.band_count = 1;
  profile.band_metadata = &band; profile.nodata_status = CUGEO_RASTER_METADATA_PRESENT;
  profile.compression = CUGEO_RASTER_COMPRESSION_NONE;
  profile.block_layout = CUGEO_RASTER_BLOCK_LAYOUT_STRIPS; profile.rows_per_strip = 4;
  auto writer = cr::raster_writer::create(argv[1], profile);
  std::array<std::uint8_t,703> pixels{};
  std::array<bool,703> valid{};
  for (std::size_t i = 0; i < pixels.size(); ++i) { pixels[i] = static_cast<std::uint8_t>((i % 37) * 3 + (i / 37) * 7); valid[i] = i % 3 != 0; }
  writer.write(cr::raster_view<const std::uint8_t>::packed_bsq(pixels.data(), pixels.size(), 37, 19, 1), sizeof(pixels));
  std::array<bool,1406> per_band{};
  try {
    writer.write_mask(cr::raster_view<const bool>::packed_bsq(per_band.data(), per_band.size(), 37, 19, 2), sizeof(per_band));
    return 3;
  } catch (const cr::error &error) {
    if (error.code() != cr::error_code::unsupported) return 4;
  }
#ifdef CUGEO_MASK_CUDA
  cudaStream_t stream;
  void *device = nullptr;
  assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  assert(cudaMalloc(&device, 8192) == cudaSuccess);
  assert(cudaMemsetAsync(device, 93, 8192, stream) == cudaSuccess);
  assert(cudaMemcpyAsync(device, valid.data(), sizeof(valid), cudaMemcpyHostToDevice, stream) == cudaSuccess);
  writer.write_mask(cr::raster_view<const bool>::packed_bsq(static_cast<const bool *>(device), valid.size(), 37, 19, 1,
                    cr::residency::cuda_device), 8192, cr::cuda_stream_ref(reinterpret_cast<std::uintptr_t>(stream)));
  assert(cudaMemsetAsync(device, 0, sizeof(valid), stream) == cudaSuccess);
  std::array<std::uint8_t,8192> canary{};
  assert(cudaMemcpyAsync(canary.data(), device, canary.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  assert(cudaStreamSynchronize(stream) == cudaSuccess);
  for (std::size_t i = sizeof(valid); i < canary.size(); ++i) assert(canary[i] == 93);
  assert(cudaFree(device) == cudaSuccess);
  assert(cudaStreamDestroy(stream) == cudaSuccess);
#else
  writer.write_mask(cr::raster_view<const bool>::packed_bsq(valid.data(), valid.size(), 37, 19, 1), sizeof(valid));
#endif
  valid.fill(false);
  std::array<std::uint8_t,1> last{255};
  cr::read_geometry_request window{}; window.abi_size = sizeof(window);
  window.image_width = 37; window.image_height = 19;
  window.window[0] = 36; window.window[1] = 18; window.window[2] = 1; window.window[3] = 1;
  writer.write_mask(cr::raster_view<const std::uint8_t>::packed_bsq(last.data(), last.size(), 1, 1, 1), sizeof(last), &window);
  writer.close(); writer.close();
  const auto receipt = writer.receipt();
  assert(receipt && receipt->mask_payload_bytes && receipt->mask_chunk_count);
#ifdef CUGEO_MASK_CUDA
  // dataset-writer-contract.md: encoded-only transfer and completed mutation.
  assert(receipt->mask_device_to_host_bytes == 95);
  assert(receipt->mask_completion_host_waits > 0);
#else
  assert(receipt->mask_device_to_host_bytes == 0);
#endif
  return 0;
}
