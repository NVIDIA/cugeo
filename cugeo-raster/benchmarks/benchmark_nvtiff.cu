// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Warm local end-to-end comparison of full-image GDAL host read and direct
// nvTIFF decode to caller-owned device memory. Output residency intentionally
// differs and is reported; this is not a kernel-only codec comparison.
#include "cugeo/raster/raster.h"
#include "gdal_oracle.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

[[noreturn]] void fail(const char *operation, const char *detail) {
  std::fprintf(stderr, "%s: %s\n", operation, detail);
  std::exit(1);
}

void cuda_ok(cudaError_t code, const char *operation) {
  if (code != cudaSuccess) fail(operation, cudaGetErrorString(code));
}

void cugeo_raster_ok(cugeo_raster_error_code code, const cugeo_raster_error &error,
                 const char *operation) {
  if (code != CUGEO_RASTER_SUCCESS) fail(operation, error.message);
}

size_t parse_size(const char *value, const char *name) {
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0) fail(name, "must be positive");
  return static_cast<size_t>(parsed);
}

cugeo_raster_raster raster(void *data, size_t bytes, size_t width, size_t height,
                       size_t bands) {
  cugeo_raster_raster result{};
  result.abi_size = sizeof(result);
  result.dtype = CUGEO_RASTER_UINT16;
  result.data = data;
  result.extent_bytes = bytes;
  result.width = width;
  result.height = height;
  result.bands = bands;
  result.band_stride_bytes = sizeof(uint16_t);
  result.pixel_stride_bytes = bands * result.band_stride_bytes;
  result.row_stride_bytes = width * result.pixel_stride_bytes;
  return result;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2.0
                               : values[middle];
}

template <typename Function>
double timed_ms(Function &&function) {
  const auto start = std::chrono::steady_clock::now();
  function();
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 5 || argc > 6)
    fail("arguments",
         "usage: benchmark_nvtiff PATH WIDTH HEIGHT BANDS [ITERATIONS]");
  const char *path = argv[1];
  const size_t width = parse_size(argv[2], "width");
  const size_t height = parse_size(argv[3], "height");
  const size_t bands = parse_size(argv[4], "bands");
  const size_t iterations = argc == 6 ? parse_size(argv[5], "iterations") : 7;
  const size_t values = width * height * bands;
  const size_t bytes = values * sizeof(uint16_t);

  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_test::GdalU16Oracle oracle(path);
  std::vector<uint16_t> reference = oracle.read(0, 0, width, height, bands);

  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");
  uint16_t *device = nullptr;
  cuda_ok(cudaMalloc(&device, bytes), "cudaMalloc(destination)");
  cugeo_raster_raster output = raster(device, bytes, width, height, bands);

  auto decode_once = [&] {
    cugeo_raster_nvtiff_decode *decode = nullptr;
    cugeo_raster_ok(cugeo_raster_decode_nvtiff(
                    path, &output, reinterpret_cast<uintptr_t>(stream), &decode,
                    &error),
                error, "cugeo_raster_decode_nvtiff");
    cugeo_raster_ok(cugeo_raster_nvtiff_decode_wait(decode, &error), error,
                "cugeo_raster_nvtiff_decode_wait");
    cugeo_raster_nvtiff_decode_release(decode);
  };
  const double nvtiff_cold_ms = timed_ms(decode_once);
  std::vector<double> nvtiff_times;
  std::vector<double> gdal_times;
  std::vector<double> gdal_device_times;
  nvtiff_times.reserve(iterations);
  gdal_times.reserve(iterations);
  gdal_device_times.reserve(iterations);
  for (size_t iteration = 0; iteration < iterations; ++iteration) {
    nvtiff_times.push_back(timed_ms(decode_once));
    gdal_times.push_back(timed_ms([&] {
      reference = oracle.read(0, 0, width, height, bands);
    }));
    gdal_device_times.push_back(timed_ms([&] {
      reference = oracle.read(0, 0, width, height, bands);
      cuda_ok(cudaMemcpyAsync(device, reference.data(), bytes,
                              cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync(GDAL staging)");
      cuda_ok(cudaStreamSynchronize(stream),
              "cudaStreamSynchronize(GDAL staging)");
    }));
  }

  decode_once();
  std::vector<uint16_t> decoded(values);
  cuda_ok(cudaMemcpy(decoded.data(), device, bytes, cudaMemcpyDeviceToHost),
          "cudaMemcpy(validation)");
  if (decoded != reference) {
    const auto mismatch =
        std::mismatch(decoded.begin(), decoded.end(), reference.begin());
    const size_t index = static_cast<size_t>(mismatch.first - decoded.begin());
    std::fprintf(stderr,
                 "correctness: nvTIFF differs from GDAL at value %zu "
                 "(actual=%u expected=%u)\n",
                 index, static_cast<unsigned>(*mismatch.first),
                 static_cast<unsigned>(*mismatch.second));
    return 1;
  }

  const double nvtiff_ms = median(nvtiff_times);
  const double gdal_ms = median(gdal_times);
  const double gdal_device_ms = median(gdal_device_times);
  std::printf(
      "{\"path\":\"%s\",\"width\":%zu,\"height\":%zu,\"bands\":%zu,"
      "\"bytes\":%zu,\"iterations\":%zu,\"nvtiff_cold_ms\":%.6f,"
      "\"nvtiff_device_median_ms\":%.6f,\"nvtiff_device_gbps\":%.3f,"
      "\"gdal_host_median_ms\":%.6f,\"gdal_host_gbps\":%.3f,"
      "\"gdal_pageable_device_median_ms\":%.6f,"
      "\"gdal_pageable_device_gbps\":%.3f}\n",
      path, width, height, bands, bytes, iterations, nvtiff_cold_ms, nvtiff_ms,
      bytes / 1e9 / (nvtiff_ms / 1000.0), gdal_ms,
      bytes / 1e9 / (gdal_ms / 1000.0), gdal_device_ms,
      bytes / 1e9 / (gdal_device_ms / 1000.0));

  cudaFree(device);
  cudaStreamDestroy(stream);
  return 0;
}
