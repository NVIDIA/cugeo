// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Concurrent, prepared nvTIFF decode benchmark for independent input files.
#include "cugeo/raster/raster.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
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

size_t checked_product(size_t left, size_t right, const char *name) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
    fail(name, "size overflow");
  return left * right;
}

uint64_t fnv1a64(const uint16_t *values, size_t count) {
  uint64_t result = UINT64_C(0xcbf29ce484222325);
  const auto *bytes = reinterpret_cast<const uint8_t *>(values);
  for (size_t index = 0; index < count * sizeof(uint16_t); ++index) {
    result ^= bytes[index];
    result *= UINT64_C(0x100000001b3);
  }
  return result;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2.0
                               : values[middle];
}

struct Lane {
  cudaStream_t stream = nullptr;
  uint16_t *device = nullptr;
  cugeo_raster_raster output{};
  cugeo_raster_nvtiff_prepared *prepared = nullptr;
};

}  // namespace

int main(int argc, char **argv) {
  if (argc < 6)
    fail("arguments",
         "usage: benchmark_nvtiff_batch WIDTH HEIGHT BANDS ITERATIONS PATH PATH...");
  const size_t width = parse_size(argv[1], "width");
  const size_t height = parse_size(argv[2], "height");
  const size_t bands = parse_size(argv[3], "bands");
  const size_t iterations = parse_size(argv[4], "iterations");
  const size_t lane_count = static_cast<size_t>(argc - 5);
  const size_t pixels = checked_product(width, height, "image pixels");
  const size_t values_per_image = checked_product(pixels, bands, "image values");
  const size_t bytes_per_image =
      checked_product(values_per_image, sizeof(uint16_t), "image bytes");
  const size_t aggregate_bytes =
      checked_product(bytes_per_image, lane_count, "aggregate bytes");

  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  std::vector<Lane> lanes(lane_count);
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  for (size_t index = 0; index < lane_count; ++index) {
    Lane &lane = lanes[index];
    cuda_ok(cudaStreamCreateWithFlags(&lane.stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags");
    cuda_ok(cudaMalloc(&lane.device, bytes_per_image), "cudaMalloc(destination)");
    lane.output.abi_size = sizeof(lane.output);
    lane.output.dtype = CUGEO_RASTER_UINT16;
    lane.output.data = lane.device;
    lane.output.extent_bytes = bytes_per_image;
    lane.output.width = width;
    lane.output.height = height;
    lane.output.bands = bands;
    lane.output.band_stride_bytes = sizeof(uint16_t);
    lane.output.pixel_stride_bytes = bands * sizeof(uint16_t);
    lane.output.row_stride_bytes = width * lane.output.pixel_stride_bytes;
  }

  size_t free_before_prepare = 0, total_device_bytes = 0;
  cuda_ok(cudaMemGetInfo(&free_before_prepare, &total_device_bytes),
          "cudaMemGetInfo(before prepare)");
  for (size_t index = 0; index < lane_count; ++index) {
    Lane &lane = lanes[index];
    cugeo_raster_ok(cugeo_raster_prepare_nvtiff(
                    argv[index + 5], reinterpret_cast<uintptr_t>(lane.stream),
                    &lane.prepared, &error),
                error, "cugeo_raster_prepare_nvtiff");
  }
  size_t free_after_prepare = 0;
  cuda_ok(cudaMemGetInfo(&free_after_prepare, &total_device_bytes),
          "cudaMemGetInfo(after prepare)");

  auto decode_all = [&] {
    std::vector<cugeo_raster_nvtiff_decode *> decodes(lane_count, nullptr);
    for (size_t index = 0; index < lane_count; ++index)
      cugeo_raster_ok(cugeo_raster_decode_nvtiff_prepared(
                      lanes[index].prepared, &lanes[index].output,
                      reinterpret_cast<uintptr_t>(lanes[index].stream),
                      &decodes[index], &error),
                  error, "cugeo_raster_decode_nvtiff_prepared");
    for (cugeo_raster_nvtiff_decode *decode : decodes) {
      cugeo_raster_ok(cugeo_raster_nvtiff_decode_wait(decode, &error), error,
                  "cugeo_raster_nvtiff_decode_wait");
      cugeo_raster_nvtiff_decode_release(decode);
    }
  };

  const auto warmup_start = std::chrono::steady_clock::now();
  decode_all();
  const double warmup_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - warmup_start)
                               .count();
  size_t free_after_warmup = 0;
  cuda_ok(cudaMemGetInfo(&free_after_warmup, &total_device_bytes),
          "cudaMemGetInfo(after warmup)");
  std::vector<double> times;
  times.reserve(iterations);
  for (size_t iteration = 0; iteration < iterations; ++iteration) {
    const auto start = std::chrono::steady_clock::now();
    decode_all();
    times.push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count());
  }

  std::vector<uint16_t> host(values_per_image);
  std::vector<uint64_t> output_hashes;
  output_hashes.reserve(lane_count);
  unsigned long long checksum = 0;
  for (const Lane &lane : lanes) {
    cuda_ok(cudaMemcpy(host.data(), lane.device, bytes_per_image,
                       cudaMemcpyDeviceToHost),
            "cudaMemcpy(validation)");
    for (uint16_t value : host) checksum += value;
    output_hashes.push_back(fnv1a64(host.data(), host.size()));
  }
  const double median_ms = median(times);
  std::printf(
      "{\"lanes\":%zu,\"width\":%zu,\"height\":%zu,\"bands\":%zu,"
      "\"bytes_per_image\":%zu,\"aggregate_bytes\":%zu,"
      "\"warmup_ms\":%.6f,\"iterations\":%zu,\"median_ms\":%.6f,"
      "\"aggregate_decoded_gbps\":%.3f,"
      "\"prepared_create_device_bytes\":%zu,"
      "\"prepared_retained_device_bytes\":%zu,"
      "\"host_handle_allocations_per_iteration\":%zu,"
      "\"timing_boundary\":\"enqueue all prepared decodes then wait and release every execution; excludes preparation and validation D2H\","
      "\"output_hash_algorithm\":\"fnv1a64-le-v1\","
      "\"checksum_u64\":%llu,\"samples_ms\":[",
      lane_count, width, height, bands, bytes_per_image, aggregate_bytes,
      warmup_ms, iterations, median_ms,
      aggregate_bytes / 1e9 / (median_ms / 1000.0),
      free_before_prepare > free_after_prepare
          ? free_before_prepare - free_after_prepare
          : 0,
      free_before_prepare > free_after_warmup
          ? free_before_prepare - free_after_warmup
          : 0,
      lane_count,
      checksum);
  for (size_t index = 0; index < times.size(); ++index)
    std::printf("%s%.6f", index == 0 ? "" : ",", times[index]);
  std::printf("],\"output_hashes\":[");
  for (size_t index = 0; index < output_hashes.size(); ++index)
    std::printf("%s\"%016llx\"", index == 0 ? "" : ",",
                static_cast<unsigned long long>(output_hashes[index]));
  std::printf("]}\n");

  for (Lane &lane : lanes) {
    cugeo_raster_nvtiff_prepared_release(lane.prepared);
    cudaFree(lane.device);
    cudaStreamDestroy(lane.stream);
  }
  return 0;
}
