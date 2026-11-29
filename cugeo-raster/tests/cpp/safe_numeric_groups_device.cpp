// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/jpeg2000.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <vector>

namespace safe = cugeo::raster::io::sentinel2;

namespace {

void check_group(const safe::subdataset_id &id, const std::filesystem::path &oracle,
                 std::size_t width, std::size_t height, std::size_t bands,
                 std::size_t repeated, CUcontext context, cudaStream_t stream) {
  auto group = safe::subdataset::open(id);
  const auto info = group.info();
  assert(info.width == width && info.height == height && info.band_count == bands);
  std::vector<std::size_t> indexes(bands);
  std::iota(indexes.begin(), indexes.end(), std::size_t{1});
  indexes.push_back(repeated);
  auto reader = group.select_bands(indexes);
  group.close();

  constexpr std::size_t chip_width = 7, chip_height = 3, padding = 12;
  const std::array<cugeo_raster_window, 2> windows{{
      {sizeof(cugeo_raster_window), 0, 2, 4, chip_width, chip_height},
      {sizeof(cugeo_raster_window), 0, 13, 2, chip_width, chip_height},
  }};
  constexpr auto sample_bytes = sizeof(std::uint16_t);
  const auto chip_pixels = chip_width * chip_height;
  const auto payload = indexes.size() * chip_pixels;
  const auto stride = payload + padding;
  std::vector<std::uint16_t> samples(windows.size() * stride);
  void *device = nullptr;
  assert(cudaMalloc(&device, samples.size() * sample_bytes) == cudaSuccess);
  assert(cudaMemsetAsync(device, 0xa5, samples.size() * sample_bytes, stream) == cudaSuccess);

  cugeo_raster_jpeg2000_batch_output_v1 output{};
  output.abi_size = sizeof(output);
  output.dtype = CUGEO_RASTER_UINT16;
  output.layout = CUGEO_RASTER_JPEG2000_BATCH_BSQ;
  output.data = device;
  output.request_count = windows.size();
  output.width = chip_width;
  output.height = chip_height;
  output.bands = indexes.size();
  output.batch_stride_bytes = stride * sample_bytes;
  output.row_stride_bytes = chip_width * sample_bytes;
  output.pixel_stride_bytes = sample_bytes;
  output.band_stride_bytes = chip_pixels * sample_bytes;
  output.extent_bytes = samples.size() * sample_bytes;
  cugeo_raster_jpeg2000_batch_options_v1 options{};
  options.abi_size = sizeof(options);
  options.context = reinterpret_cast<std::uintptr_t>(context);
  options.stream = reinterpret_cast<std::uintptr_t>(stream);
  options.max_compressed_bytes = 1 << 20;
  const auto receipt = reader.read_many(windows, output, options);
  reader.close();
  assert(receipt.request_count == windows.size());
  assert(receipt.requested_bytes == windows.size() * payload * sample_bytes);
  assert(cudaMemcpy(samples.data(), device, output.extent_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  assert(cudaFree(device) == cudaSuccess);

  std::vector<std::uint16_t> reference(width * height * bands);
  std::ifstream input(oracle, std::ios::binary);
  input.read(reinterpret_cast<char *>(reference.data()),
             static_cast<std::streamsize>(reference.size() * sample_bytes));
  assert(input && input.peek() == EOF);
  for (std::size_t request = 0; request < windows.size(); ++request) {
    for (std::size_t band = 0; band < indexes.size(); ++band) {
      for (std::size_t y = 0; y < chip_height; ++y) {
        for (std::size_t x = 0; x < chip_width; ++x) {
          const auto source = ((indexes[band] - 1) * height + windows[request].y + y) * width
                              + windows[request].x + x;
          const auto destination = request * stride + (band * chip_height + y) * chip_width + x;
          assert(samples[destination] == reference[source]);
        }
      }
    }
    for (std::size_t offset = payload; offset < stride; ++offset) {
      assert(samples[request * stride + offset] == 0xa5a5);
    }
  }
}

}  // namespace

int main() {
  const auto fixture = std::filesystem::absolute("tests/data/sentinel2_safe/SUBDATASETS");
  auto product = safe::product::open((fixture / "L2A.SAFE").string());
  const auto ids = product.subdatasets();
  product.close();
  assert(ids.size() == 4);
  assert(ids[0].selector == CUGEO_RASTER_SENTINEL2_SUBDATASET_10M);
  assert(ids[1].selector == CUGEO_RASTER_SENTINEL2_SUBDATASET_20M);
  assert(ids[2].selector == CUGEO_RASTER_SENTINEL2_SUBDATASET_60M);
  assert(cudaSetDevice(0) == cudaSuccess);
  assert(cudaFree(nullptr) == cudaSuccess);
  CUcontext context = nullptr;
  assert(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context != nullptr);
  cudaStream_t stream = nullptr;
  assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  const auto pixels = fixture / "PIXELS/L2A";
  check_group(ids[0], pixels / "10m/full.raw", 384, 192, 4, 3, context, stream);
  check_group(ids[1], pixels / "20m/full.raw", 192, 96, 11, 9, context, stream);
  check_group(ids[2], pixels / "60m/full.raw", 64, 32, 7, 5, context, stream);
  assert(cudaStreamDestroy(stream) == cudaSuccess);
}
