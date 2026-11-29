// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/jpeg2000.hpp>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace safe = cugeo::raster::io::sentinel2;

static void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}

static void check_tci(const std::string &level, CUcontext context, cudaStream_t stream) {
  const std::string fixture = "tests/data/sentinel2_safe/SUBDATASETS/";
  auto product = safe::product::open(fixture + level + ".SAFE");
  const auto ids = product.subdatasets();
  const auto identifier = std::find_if(ids.begin(), ids.end(), [](const auto &id) {
    return id.selector == CUGEO_RASTER_SENTINEL2_SUBDATASET_TCI;
  });
  require(identifier != ids.end(), "SAFE did not advertise TCI");
  product.close();
  auto group = safe::subdataset::open(*identifier);
  const auto info = group.info();
  require(info.band_count == 3 && info.sample_type == CUGEO_RASTER_SAMPLE_UINT8,
          "expected three UInt8 channels");
  const auto columns = info.width;
  const auto rows = info.height;
  std::ifstream input(fixture + "PIXELS/" + level + "/TCI/full.raw", std::ios::binary);
  const std::vector<std::uint8_t> oracle((std::istreambuf_iterator<char>(input)), {});
  require(oracle.size() == 3 * rows * columns, "GDAL TCI oracle is required");

  constexpr std::array<std::size_t, 3> rgb{1, 2, 3}, repeated{3, 1, 3};
  constexpr std::array<std::size_t, 1> green{2};
  const auto read = [&](std::span<const std::size_t> bands, cugeo_raster_window window) {
    const auto plane = window.width * window.height;
    const auto samples = bands.size() * plane;
    void *destination = nullptr;
    require(cudaMalloc(&destination, samples) == cudaSuccess, "allocate TCI output");
    const std::unique_ptr<void, decltype(&cudaFree)> device(destination, &cudaFree);

    const cugeo_raster_jpeg2000_batch_output_v1 output{
        .abi_size = sizeof(output), .flags = 0, .dtype = CUGEO_RASTER_SAMPLE_UINT8,
        .layout = CUGEO_RASTER_JPEG2000_BATCH_BSQ, .data = device.get(),
        .request_count = 1, .width = window.width, .height = window.height, .bands = bands.size(),
        .batch_stride_bytes = samples, .row_stride_bytes = window.width,
        .pixel_stride_bytes = 1, .band_stride_bytes = plane, .extent_bytes = samples, .reserved = {},
    };
    cugeo_raster_jpeg2000_batch_options_v1 options{};
    options.abi_size = sizeof(options);
    options.context = reinterpret_cast<std::uintptr_t>(context);
    options.stream = reinterpret_cast<std::uintptr_t>(stream);
    options.max_compressed_bytes = 1 << 20;
    auto reader = group.select_bands(bands);
    const auto receipt = reader.read_many(std::span(&window, 1), output, options);
    reader.close();
    require(receipt.request_count == 1 && receipt.requested_bytes == samples, "TCI receipt size");

    std::vector<std::uint8_t> actual(samples);
    require(cudaMemcpy(actual.data(), device.get(), samples, cudaMemcpyDeviceToHost) == cudaSuccess,
            "copy TCI pixels");
    for (std::size_t band = 0; band < bands.size(); ++band) {
      for (std::size_t y = 0; y < window.height; ++y) {
        for (std::size_t x = 0; x < window.width; ++x) {
          const auto source = ((bands[band] - 1) * rows + window.y + y) * columns + window.x + x;
          const auto target = band * plane + y * window.width + x;
          require(actual[target] == oracle[source], "GDAL TCI pixel mismatch");
        }
      }
    }
  };
  read(rgb, {sizeof(cugeo_raster_window), 0, 0, 0, columns, rows});
  read(green, {sizeof(cugeo_raster_window), 0, 2, 4, 7, 3});
  read(repeated, {sizeof(cugeo_raster_window), 0, 13, 2, 7, 3});
  group.close();
}

int main() {
  try {
    require(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess, "initialize CUDA");
    CUcontext context = nullptr;
    cudaStream_t stream = nullptr;
    require(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context != nullptr, "get CUDA context");
    require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "create stream");
    check_tci("L1C", context, stream);
    check_tci("L2A", context, stream);
    cugeo::raster::io::jpeg2000::pool::shutdown_default();
    require(cudaStreamDestroy(stream) == cudaSuccess, "destroy stream");
    std::cout << "typed L1C and L2A TCI full, scalar and repeated GDAL pixels passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
