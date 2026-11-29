// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Matched compute-only benchmark for the owned pitched-BIP CUDA sampler.
#include "cugeo/raster/cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDtypeU16 = 2;
constexpr uint32_t kBilinear = 2;
constexpr uint32_t kRouteBip = 2;
constexpr uint32_t kRouteGeneric = 4;
constexpr uint32_t kBackendGeneric = 2;
constexpr uint32_t kBackendBipSpecialized = 4;

[[noreturn]] void fail(const char *operation, const char *detail) {
  std::fprintf(stderr, "%s: %s\n", operation, detail);
  std::exit(1);
}

void cuda_ok(cudaError_t code, const char *operation) {
  if (code != cudaSuccess) fail(operation, cudaGetErrorString(code));
}

void internal_ok(int code, const char *operation) {
  if (code != 0) fail(operation, cugeo_raster_cuda_error_string(code));
}

size_t parse_size(const char *value, const char *name) {
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0 ||
      parsed > static_cast<unsigned long long>(SIZE_MAX))
    fail(name, "must be a positive size_t");
  return static_cast<size_t>(parsed);
}

uint64_t fnv1a(const uint8_t *values, size_t bytes) {
  uint64_t hash = 14695981039346656037ull;
  for (size_t index = 0; index < bytes; ++index) {
    hash ^= values[index];
    hash *= 1099511628211ull;
  }
  return hash;
}

std::string uuid_string(const cudaUUID_t &uuid) {
  char value[33];
  for (size_t index = 0; index < 16; ++index)
    std::snprintf(value + index * 2, 3, "%02x",
                  static_cast<unsigned char>(uuid.bytes[index]));
  value[32] = '\0';
  return value;
}

const char *environment(const char *name) {
  const char *value = std::getenv(name);
  return value == nullptr ? "unknown" : value;
}

struct DeviceBytes {
  uint8_t *pointer = nullptr;
  size_t bytes = 0;

  explicit DeviceBytes(size_t count) : bytes(count) {
    cuda_ok(cudaMalloc(&pointer, bytes), "cudaMalloc");
  }

  DeviceBytes(const DeviceBytes &) = delete;
  DeviceBytes &operator=(const DeviceBytes &) = delete;

  ~DeviceBytes() {
    if (pointer != nullptr) cudaFree(pointer);
  }
};

struct PitchedRaster {
  uint8_t *pointer = nullptr;
  size_t pitch = 0;
  size_t row_bytes = 0;
  size_t height = 0;

  PitchedRaster(size_t logical_row_bytes, size_t rows)
      : row_bytes(logical_row_bytes), height(rows) {
    cuda_ok(cudaMallocPitch(reinterpret_cast<void **>(&pointer), &pitch,
                            row_bytes, height),
            "cudaMallocPitch");
    if (pitch <= row_bytes)
      fail("cudaMallocPitch", "default workload did not produce row padding");
  }

  PitchedRaster(const PitchedRaster &) = delete;
  PitchedRaster &operator=(const PitchedRaster &) = delete;

  ~PitchedRaster() {
    if (pointer != nullptr) cudaFree(pointer);
  }

  size_t bytes() const { return pitch * height; }
};

struct RunBuffers {
  PitchedRaster output;
  DeviceBytes status;
  DeviceBytes validity;

  RunBuffers(size_t row_bytes, size_t height, size_t pixels)
      : output(row_bytes, height),
        status(pixels),
        validity((pixels + 7) / 8) {}
};

struct Snapshot {
  std::vector<uint8_t> output;
  std::vector<uint8_t> status;
  std::vector<uint8_t> validity;
};

struct Timing {
  double device_ms = 0.0;
  double submission_us = 0.0;
  uint32_t backend = 0;
};

CugeoRasterCudaParams params(const PitchedRaster &source,
                          const RunBuffers &destination, size_t width,
                          size_t height, uint32_t route) {
  CugeoRasterCudaParams value{};
  value.nodata_policy = 0;
  value.invalid_output_policy = 0;
  value.source = source.pointer;
  value.destination = destination.output.pointer;
  value.destination_validity = destination.validity.pointer;
  value.status = destination.status.pointer;
  value.source_width = width;
  value.source_height = height;
  value.destination_width = width;
  value.destination_height = height;
  value.bands = 3;
  value.source_row_stride = source.pitch;
  value.source_pixel_stride = 3 * sizeof(uint16_t);
  value.source_band_stride = sizeof(uint16_t);
  value.destination_row_stride = destination.output.pitch;
  value.destination_pixel_stride = 3 * sizeof(uint16_t);
  value.destination_band_stride = sizeof(uint16_t);
  value.dtype = kDtypeU16;
  value.interpolation = kBilinear;
  value.source_compute_route = route;
  value.destination_to_source[0] = 0.25;
  value.destination_to_source[1] = 1.0;
  value.destination_to_source[3] = 0.25;
  value.destination_to_source[5] = 1.0;
  return value;
}

void seed_output(RunBuffers &buffers, cudaStream_t stream) {
  cuda_ok(cudaMemsetAsync(buffers.output.pointer, 0xcd,
                          buffers.output.bytes(), stream),
          "cudaMemsetAsync(output)");
  cuda_ok(cudaMemsetAsync(buffers.status.pointer, 0xa5, buffers.status.bytes,
                          stream),
          "cudaMemsetAsync(status)");
  cuda_ok(cudaMemsetAsync(buffers.validity.pointer, 0xa5,
                          buffers.validity.bytes, stream),
          "cudaMemsetAsync(validity)");
}

uint32_t execute_once(const CugeoRasterCudaParams &value, cudaStream_t stream) {
  void *event = nullptr;
  uint32_t backend = 0;
  internal_ok(cugeo_raster_cuda_enqueue(&value,
                                    reinterpret_cast<uintptr_t>(stream),
                                    &event, &backend),
              "cugeo_raster_cuda_enqueue");
  internal_ok(cugeo_raster_cuda_event_wait(event), "cugeo_raster_cuda_event_wait");
  cugeo_raster_cuda_event_release(event);
  return backend;
}

Snapshot snapshot(const RunBuffers &buffers) {
  Snapshot result{std::vector<uint8_t>(buffers.output.bytes()),
                  std::vector<uint8_t>(buffers.status.bytes),
                  std::vector<uint8_t>(buffers.validity.bytes)};
  cuda_ok(cudaMemcpy(result.output.data(), buffers.output.pointer,
                     result.output.size(), cudaMemcpyDeviceToHost),
          "cudaMemcpy(output)");
  cuda_ok(cudaMemcpy(result.status.data(), buffers.status.pointer,
                     result.status.size(), cudaMemcpyDeviceToHost),
          "cudaMemcpy(status)");
  cuda_ok(cudaMemcpy(result.validity.data(), buffers.validity.pointer,
                     result.validity.size(), cudaMemcpyDeviceToHost),
          "cudaMemcpy(validity)");
  return result;
}

Timing measure_once(CugeoRasterCudaParams value, uint32_t expected_backend,
                    cudaStream_t stream, cudaEvent_t start, cudaEvent_t stop) {
  cuda_ok(cudaEventRecord(start, stream), "cudaEventRecord(start)");
  void *completion = nullptr;
  uint32_t backend = 0;
  const auto host_start = std::chrono::steady_clock::now();
  internal_ok(cugeo_raster_cuda_enqueue(&value, reinterpret_cast<uintptr_t>(stream),
                                    &completion, &backend),
              "cugeo_raster_cuda_enqueue(measured)");
  const auto host_submitted = std::chrono::steady_clock::now();
  if (backend != expected_backend) fail("measured", "backend route changed");
  cuda_ok(cudaEventRecord(stop, stream), "cudaEventRecord(stop)");
  cuda_ok(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
  float milliseconds = 0.0f;
  cuda_ok(cudaEventElapsedTime(&milliseconds, start, stop),
          "cudaEventElapsedTime");
  cugeo_raster_cuda_event_release(completion);
  return Timing{
      milliseconds,
      std::chrono::duration<double, std::micro>(host_submitted - host_start)
          .count(),
      backend,
  };
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2.0
                                : values[middle];
}

void print_samples(const char *name, const std::vector<double> &values) {
  std::printf("\"%s\":[", name);
  for (size_t index = 0; index < values.size(); ++index)
    std::printf(index == 0 ? "%.9f" : ",%.9f", values[index]);
  std::printf("]");
}

}  // namespace

int main(int argc, char **argv) {
  size_t width = 1001;
  size_t height = 997;
  size_t warmup = 5;
  size_t iterations = 30;
  for (int argument = 1; argument < argc; ++argument) {
    if (std::strcmp(argv[argument], "--width") == 0 && argument + 1 < argc)
      width = parse_size(argv[++argument], "width");
    else if (std::strcmp(argv[argument], "--height") == 0 &&
             argument + 1 < argc)
      height = parse_size(argv[++argument], "height");
    else if (std::strcmp(argv[argument], "--warmup") == 0 &&
             argument + 1 < argc)
      warmup = parse_size(argv[++argument], "warmup");
    else if (std::strcmp(argv[argument], "--iterations") == 0 &&
             argument + 1 < argc)
      iterations = parse_size(argv[++argument], "iterations");
    else
      fail("arguments",
           "usage: benchmark_compute_specialization [--width N] [--height N] "
           "[--warmup N] [--iterations N]");
  }
  if (width > SIZE_MAX / 3 / sizeof(uint16_t) || height > SIZE_MAX / width)
    fail("shape", "raster size overflows size_t");
  const size_t row_bytes = width * 3 * sizeof(uint16_t);
  const size_t pixels = width * height;

  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  cudaDeviceProp properties{};
  cuda_ok(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
  int driver = 0;
  int runtime = 0;
  cuda_ok(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
  cuda_ok(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");

  PitchedRaster source(row_bytes, height);
  RunBuffers specialized(row_bytes, height, pixels);
  RunBuffers generic(row_bytes, height, pixels);
  std::vector<uint16_t> host_source(pixels * 3);
  for (size_t index = 0; index < host_source.size(); ++index)
    host_source[index] = static_cast<uint16_t>((index * 17 + 23) % 65521);
  cuda_ok(cudaMemsetAsync(source.pointer, 0xa5, source.bytes(), stream),
          "cudaMemsetAsync(source padding)");
  cuda_ok(cudaMemcpy2DAsync(source.pointer, source.pitch, host_source.data(),
                            row_bytes, row_bytes, height,
                            cudaMemcpyHostToDevice, stream),
          "cudaMemcpy2DAsync(source)");
  seed_output(specialized, stream);
  seed_output(generic, stream);
  cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(setup)");

  const CugeoRasterCudaParams specialized_params =
      params(source, specialized, width, height, kRouteBip);
  const CugeoRasterCudaParams generic_params =
      params(source, generic, width, height, kRouteGeneric);
  CugeoRasterCudaParams malformed_specialized = specialized_params;
  malformed_specialized.source_band_stride = 2 * sizeof(uint16_t);
  const Snapshot rejected_seed = snapshot(specialized);
  void *rejected_event = reinterpret_cast<void *>(uintptr_t{1});
  uint32_t rejected_backend = 99;
  if (cugeo_raster_cuda_enqueue(&malformed_specialized,
                            reinterpret_cast<uintptr_t>(stream),
                            &rejected_event, &rejected_backend) == 0 ||
      rejected_event != nullptr || rejected_backend != 0)
    fail("correctness", "malformed BIP specialization did not reject atomically");
  const Snapshot rejected_result = snapshot(specialized);
  if (rejected_result.output != rejected_seed.output ||
      rejected_result.status != rejected_seed.status ||
      rejected_result.validity != rejected_seed.validity)
    fail("correctness", "rejected BIP specialization modified output");
  if (execute_once(specialized_params, stream) != kBackendBipSpecialized)
    fail("correctness", "BIP route did not execute the specialized backend");
  if (execute_once(generic_params, stream) != kBackendGeneric)
    fail("correctness", "generic route did not execute the generic backend");
  const Snapshot specialized_snapshot = snapshot(specialized);
  const Snapshot generic_snapshot = snapshot(generic);
  if (specialized_snapshot.output != generic_snapshot.output ||
      specialized_snapshot.status != generic_snapshot.status ||
      specialized_snapshot.validity != generic_snapshot.validity)
    fail("correctness", "specialized output differs from the generic oracle");

  for (size_t row = 0; row < height; ++row)
    for (size_t byte = row_bytes; byte < specialized.output.pitch; ++byte)
      if (specialized_snapshot.output[row * specialized.output.pitch + byte] !=
              0xcd ||
          generic_snapshot.output[row * generic.output.pitch + byte] != 0xcd)
        fail("correctness", "destination row padding changed");
  if (pixels % 8 != 0) {
    const uint8_t active = static_cast<uint8_t>((uint8_t{1} << (pixels % 8)) - 1);
    if ((specialized_snapshot.validity.back() & ~active) != (0xa5 & ~active))
      fail("correctness", "inactive validity bits changed");
  }
  std::vector<uint8_t> source_before(source.bytes());
  cuda_ok(cudaMemcpy(source_before.data(), source.pointer, source.bytes(),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(source before timing)");

  seed_output(specialized, stream);
  seed_output(generic, stream);
  cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(timing reset)");
  for (size_t index = 0; index < warmup; ++index) {
    if (execute_once(generic_params, stream) != kBackendGeneric ||
        execute_once(specialized_params, stream) != kBackendBipSpecialized)
      fail("warmup", "backend route changed");
  }
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cuda_ok(cudaEventCreate(&start), "cudaEventCreate(start)");
  cuda_ok(cudaEventCreate(&stop), "cudaEventCreate(stop)");
  std::vector<double> generic_device_ms;
  std::vector<double> specialized_device_ms;
  std::vector<double> generic_submission_us;
  std::vector<double> specialized_submission_us;
  generic_device_ms.reserve(iterations);
  specialized_device_ms.reserve(iterations);
  generic_submission_us.reserve(iterations);
  specialized_submission_us.reserve(iterations);
  auto record = [](const Timing &sample, std::vector<double> &device,
                   std::vector<double> &submission) {
    device.push_back(sample.device_ms);
    submission.push_back(sample.submission_us);
  };
  for (size_t index = 0; index < iterations; ++index) {
    if (index % 2 == 0) {
      record(measure_once(generic_params, kBackendGeneric, stream, start, stop),
             generic_device_ms, generic_submission_us);
      record(measure_once(specialized_params, kBackendBipSpecialized, stream,
                          start, stop),
             specialized_device_ms, specialized_submission_us);
    } else {
      record(measure_once(specialized_params, kBackendBipSpecialized, stream,
                          start, stop),
             specialized_device_ms, specialized_submission_us);
      record(measure_once(generic_params, kBackendGeneric, stream, start, stop),
             generic_device_ms, generic_submission_us);
    }
  }
  cuda_ok(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
  cuda_ok(cudaEventDestroy(start), "cudaEventDestroy(start)");
  std::vector<uint8_t> source_after(source.bytes());
  cuda_ok(cudaMemcpy(source_after.data(), source.pointer, source.bytes(),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(source after timing)");
  if (source_after != source_before)
    fail("correctness", "source pixels or row padding changed");
  const double generic_median_ms = median(generic_device_ms);
  const double specialized_median_ms = median(specialized_device_ms);
  const double observed_ratio = generic_median_ms / specialized_median_ms;

  std::printf(
      "{\"schema_version\":1,\"kind\":\"cugeo-raster-pitched-bip-compute-specialization\","
      "\"revision\":\"%s\",\"cargo_lock_sha256\":\"%s\",\"worktree\":\"%s\","
      "\"gpu\":\"%s\",\"gpu_uuid\":\"%s\",\"driver_version\":%d,"
      "\"cuda_runtime_version\":%d,\"cuda_toolkit_header_version\":%d,"
      "\"compiled_sm\":\"%s\",\"width\":%zu,\"height\":%zu,\"bands\":3,"
      "\"dtype\":\"uint16\",\"interpolation\":\"bilinear\","
      "\"transform_offset\":0.25,\"source_layout\":\"pitched-bip\","
      "\"source_row_pitch\":%zu,\"specialized_destination_row_pitch\":%zu,"
      "\"generic_destination_row_pitch\":%zu,\"stream\":\"non-default\","
      "\"warmup\":%zu,\"iterations\":%zu,\"order\":\"alternating AB/BA\","
      "\"timing_boundary\":\"one CUDA event pair per sampler submission on the caller stream; allocation and H2D/D2H excluded\","
      "\"cache_policy\":\"uncontrolled\",\"power_clock_controlled\":false,"
      "\"correctness\":\"exact specialized/generic pixels,status,validity,padding; malformed specialization rejects without mutation\","
      "\"output_fnv1a64\":\"%016llx\",\"status_fnv1a64\":\"%016llx\","
      "\"validity_fnv1a64\":\"%016llx\",\"generic_backend\":%u,"
      "\"specialized_backend\":%u,\"generic_device_median_ms\":%.9f,"
      "\"specialized_device_median_ms\":%.9f,\"observed_ratio\":%.9f,",
      environment("CUGEO_RASTER_BENCH_REVISION"),
      environment("CUGEO_RASTER_BENCH_CARGO_LOCK_SHA256"),
      environment("CUGEO_RASTER_BENCH_WORKTREE_STATE"), properties.name,
      uuid_string(properties.uuid).c_str(), driver, runtime, CUDART_VERSION,
      environment("CUGEO_RASTER_BENCH_COMPILED_SM"), width, height, source.pitch,
      specialized.output.pitch, generic.output.pitch, warmup, iterations,
      static_cast<unsigned long long>(fnv1a(
          specialized_snapshot.output.data(), specialized_snapshot.output.size())),
      static_cast<unsigned long long>(fnv1a(
          specialized_snapshot.status.data(), specialized_snapshot.status.size())),
      static_cast<unsigned long long>(fnv1a(specialized_snapshot.validity.data(),
                                           specialized_snapshot.validity.size())),
      kBackendGeneric, kBackendBipSpecialized, generic_median_ms,
      specialized_median_ms, observed_ratio);
  print_samples("generic_device_ms_samples", generic_device_ms);
  std::printf(",");
  print_samples("specialized_device_ms_samples", specialized_device_ms);
  std::printf(",");
  print_samples("generic_submission_us_samples", generic_submission_us);
  std::printf(",");
  print_samples("specialized_submission_us_samples", specialized_submission_us);
  std::printf("}\n");

  cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  return 0;
}
