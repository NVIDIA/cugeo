// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GPU-only nvTIFF wall-time benchmark. Unlike benchmark_nvtiff.cu, this does
// not require GDAL development headers and is suitable for allocator A/Bs.
#include "cugeo/raster/raster.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
         "usage: benchmark_nvtiff_device PATH WIDTH HEIGHT BANDS [ITERATIONS]");
  const char *path = argv[1];
  const size_t width = parse_size(argv[2], "width");
  const size_t height = parse_size(argv[3], "height");
  const size_t bands = parse_size(argv[4], "bands");
  const size_t iterations = argc == 6 ? parse_size(argv[5], "iterations") : 20;
  const size_t values = width * height * bands;
  const size_t bytes = values * sizeof(uint16_t);

  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");
  uint16_t *device = nullptr;
  cuda_ok(cudaMalloc(&device, bytes), "cudaMalloc(destination)");
  cugeo_raster_raster output{};
  output.abi_size = sizeof(output);
  output.dtype = CUGEO_RASTER_UINT16;
  output.data = device;
  output.extent_bytes = bytes;
  output.width = width;
  output.height = height;
  output.bands = bands;
  output.band_stride_bytes = sizeof(uint16_t);
  output.pixel_stride_bytes = bands * output.band_stride_bytes;
  output.row_stride_bytes = width * output.pixel_stride_bytes;
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);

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

  const double cold_ms = timed_ms(decode_once);
  std::vector<double> times;
  times.reserve(iterations);
  for (size_t iteration = 0; iteration < iterations; ++iteration)
    times.push_back(timed_ms(decode_once));

  size_t free_before_prepare = 0, total_device_bytes = 0;
  cuda_ok(cudaMemGetInfo(&free_before_prepare, &total_device_bytes),
          "cudaMemGetInfo(before prepare)");
  cugeo_raster_nvtiff_prepared *prepared = nullptr;
  cugeo_raster_ok(cugeo_raster_prepare_nvtiff(
                  path, reinterpret_cast<uintptr_t>(stream), &prepared, &error),
              error, "cugeo_raster_prepare_nvtiff");
  size_t free_after_prepare = 0;
  cuda_ok(cudaMemGetInfo(&free_after_prepare, &total_device_bytes),
          "cudaMemGetInfo(after prepare)");
  auto prepared_decode_once = [&] {
    cugeo_raster_nvtiff_decode *decode = nullptr;
    cugeo_raster_ok(cugeo_raster_decode_nvtiff_prepared(prepared, &output, reinterpret_cast<uintptr_t>(stream), &decode, &error),
                error, "cugeo_raster_decode_nvtiff_prepared");
    cugeo_raster_ok(cugeo_raster_nvtiff_decode_wait(decode, &error), error,
                "cugeo_raster_nvtiff_decode_wait(prepared)");
    cugeo_raster_nvtiff_decode_release(decode);
  };
  prepared_decode_once();
  size_t free_after_first_decode = 0;
  cuda_ok(cudaMemGetInfo(&free_after_first_decode, &total_device_bytes),
          "cudaMemGetInfo(after first prepared decode)");
  std::vector<double> prepared_times;
  prepared_times.reserve(iterations);
  for (size_t iteration = 0; iteration < iterations; ++iteration)
    prepared_times.push_back(timed_ms(prepared_decode_once));

  cugeo_raster_nvtiff_decode *in_flight = nullptr;
  cugeo_raster_ok(
      cugeo_raster_decode_nvtiff_prepared(prepared, &output, reinterpret_cast<uintptr_t>(stream), &in_flight, &error),
      error, "cugeo_raster_decode_nvtiff_prepared(in-flight guard setup)");
  cugeo_raster_nvtiff_decode *rejected = nullptr;
  if (cugeo_raster_decode_nvtiff_prepared(prepared, &output, reinterpret_cast<uintptr_t>(stream), &rejected, &error) ==
      CUGEO_RASTER_SUCCESS)
    fail("prepared one-in-flight guard", "accepted a concurrent decode");
  cugeo_raster_ok(cugeo_raster_nvtiff_decode_wait(in_flight, &error), error,
              "cugeo_raster_nvtiff_decode_wait(in-flight guard)");
  cugeo_raster_nvtiff_decode_release(in_flight);

  std::vector<uint16_t> result(values);
  cuda_ok(cudaMemcpy(result.data(), device, bytes, cudaMemcpyDeviceToHost),
          "cudaMemcpy(validation)");
  uint64_t checksum = 0;
  for (uint16_t value : result) checksum += value;
  const double median_ms = median(times);
  const double prepared_median_ms = median(prepared_times);
  cugeo_raster_nvtiff_prepared_release(prepared);
  size_t free_after_release = 0;
  cuda_ok(cudaMemGetInfo(&free_after_release, &total_device_bytes),
          "cudaMemGetInfo(after prepared release)");
  cugeo_raster_nvtiff_prepared *lifetime_prepared = nullptr;
  cugeo_raster_ok(cugeo_raster_prepare_nvtiff(path, reinterpret_cast<uintptr_t>(stream),
                                     &lifetime_prepared, &error),
              error, "cugeo_raster_prepare_nvtiff(lifetime)");
  cugeo_raster_nvtiff_decode *lifetime_decode = nullptr;
  cugeo_raster_ok(cugeo_raster_decode_nvtiff_prepared(lifetime_prepared, &output, reinterpret_cast<uintptr_t>(stream),
                                             &lifetime_decode, &error),
              error, "cugeo_raster_decode_nvtiff_prepared(lifetime)");
  cugeo_raster_nvtiff_prepared_release(lifetime_prepared);
  cugeo_raster_ok(cugeo_raster_nvtiff_decode_wait(lifetime_decode, &error), error,
              "cugeo_raster_nvtiff_decode_wait(lifetime)");
  cugeo_raster_nvtiff_decode_release(lifetime_decode);
  const size_t create_device_bytes = free_before_prepare > free_after_prepare
                                         ? free_before_prepare - free_after_prepare
                                         : 0;
  const size_t retained_device_bytes =
      free_before_prepare > free_after_first_decode
          ? free_before_prepare - free_after_first_decode
          : 0;
  std::printf(
      "{\"path\":\"%s\",\"width\":%zu,\"height\":%zu,\"bands\":%zu,"
      "\"bytes\":%zu,\"iterations\":%zu,\"cold_ms\":%.6f,"
      "\"median_ms\":%.6f,\"decoded_gbps\":%.3f,"
      "\"prepared_median_ms\":%.6f,"
      "\"prepared_decoded_gbps\":%.3f,"
      "\"prepared_create_device_bytes\":%zu,"
      "\"prepared_retained_device_bytes\":%zu,"
      "\"device_bytes_recovered_after_release\":%zu,"
      "\"checksum_u64\":%llu}\n",
      path, width, height, bands, bytes, iterations, cold_ms, median_ms,
      bytes / 1e9 / (median_ms / 1000.0), prepared_median_ms,
      bytes / 1e9 / (prepared_median_ms / 1000.0), create_device_bytes,
      retained_device_bytes,
      free_after_release > free_after_first_decode
          ? free_after_release - free_after_first_decode
          : 0,
      static_cast<unsigned long long>(checksum));
  cudaFree(device);
  cudaStreamDestroy(stream);
  return 0;
}
