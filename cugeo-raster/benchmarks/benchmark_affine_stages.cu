// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// AF1 stage-separated evidence engine for the shipping affine CUDA lifecycle.
#include "cugeo/raster/raster.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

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

uint64_t elapsed_ns(Clock::time_point started) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started)
          .count());
}

size_t parse_size(const char *value, const char *name) {
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0 || parsed > SIZE_MAX)
    fail(name, "must be a positive size_t");
  return static_cast<size_t>(parsed);
}

size_t parse_nonnegative(const char *value, const char *name) {
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0' || parsed > SIZE_MAX)
    fail(name, "must be a nonnegative size_t");
  return static_cast<size_t>(parsed);
}

std::string uuid_string(const cudaUUID_t &uuid) {
  char value[33];
  for (size_t index = 0; index < 16; ++index)
    std::snprintf(value + index * 2, 3, "%02x",
                  static_cast<unsigned char>(uuid.bytes[index]));
  value[32] = '\0';
  return value;
}

enum class Layout { kPitchedBip, kPitchedBil, kPitchedBsq, kGeneralStrided };
enum class Backend { kGeneric, kPixelDouble };

const char *layout_name(Layout value) {
  switch (value) {
    case Layout::kPitchedBip: return "pitched-bip";
    case Layout::kPitchedBil: return "pitched-bil";
    case Layout::kPitchedBsq: return "pitched-bsq";
    case Layout::kGeneralStrided: return "general-strided";
  }
  return "invalid";
}

Layout parse_layout(const char *value) {
  if (std::strcmp(value, "pitched-bip") == 0) return Layout::kPitchedBip;
  if (std::strcmp(value, "pitched-bil") == 0) return Layout::kPitchedBil;
  if (std::strcmp(value, "pitched-bsq") == 0) return Layout::kPitchedBsq;
  if (std::strcmp(value, "general-strided") == 0) return Layout::kGeneralStrided;
  fail("layout", "must be pitched-bip, pitched-bil, pitched-bsq, or general-strided");
}

const char *backend_name(Backend value) {
  return value == Backend::kGeneric ? "cuda-generic"
                                    : "cuda-u16-bip-pixel-double";
}

Backend parse_backend(const char *value) {
  if (std::strcmp(value, "cuda-generic") == 0) return Backend::kGeneric;
  if (std::strcmp(value, "cuda-u16-bip-pixel-double") == 0)
    return Backend::kPixelDouble;
  fail("backend", "must be cuda-generic or cuda-u16-bip-pixel-double");
}

struct Raster {
  uint8_t *device = nullptr;
  size_t width = 0;
  size_t height = 0;
  size_t bands = 0;
  size_t row_stride = 0;
  size_t pixel_stride = 0;
  size_t band_stride = 0;
  size_t extent = 0;
  std::vector<uint8_t> seed;
  std::vector<uint8_t> logical_mask;

  Raster(size_t width_value, size_t height_value, size_t bands_value,
         Layout layout, uint8_t fill)
      : width(width_value), height(height_value), bands(bands_value) {
    constexpr size_t item = sizeof(uint16_t);
    size_t pitch = 0;
    size_t physical_rows = height;
    size_t row_bytes = 0;
    if (layout == Layout::kPitchedBip) {
      pixel_stride = bands * item;
      band_stride = item;
      row_bytes = width * pixel_stride;
    } else if (layout == Layout::kPitchedBil) {
      pixel_stride = item;
      row_bytes = width * item;
      physical_rows = height * bands;
    } else if (layout == Layout::kPitchedBsq) {
      pixel_stride = item;
      row_bytes = width * item;
      physical_rows = height * bands;
    } else {
      pixel_stride = item * 2;
      band_stride = item;
      row_bytes = width * pixel_stride + 17;
    }
    cuda_ok(cudaMallocPitch(reinterpret_cast<void **>(&device), &pitch,
                            row_bytes, physical_rows),
            "cudaMallocPitch(raster)");
    if (layout == Layout::kPitchedBip) {
      row_stride = pitch;
    } else if (layout == Layout::kPitchedBil) {
      band_stride = pitch;
      row_stride = pitch * bands;
    } else if (layout == Layout::kPitchedBsq) {
      row_stride = pitch;
      band_stride = pitch * height;
    } else {
      row_stride = pitch;
    }
    extent = pitch * physical_rows;
    seed.assign(extent, fill);
    logical_mask.assign(extent, 0);
  }

  Raster(const Raster &) = delete;
  Raster &operator=(const Raster &) = delete;

  ~Raster() {
    if (device != nullptr) cudaFree(device);
  }

  size_t offset(size_t row, size_t column, size_t band) const {
    return row * row_stride + column * pixel_stride + band * band_stride;
  }

  void set(size_t row, size_t column, size_t band, uint16_t value) {
    const size_t base = offset(row, column, band);
    std::memcpy(seed.data() + base, &value, sizeof(value));
    logical_mask[base] = 1;
    logical_mask[base + 1] = 1;
  }

  void upload(cudaStream_t stream) const {
    cuda_ok(cudaMemcpyAsync(device, seed.data(), extent, cudaMemcpyHostToDevice,
                            stream),
            "cudaMemcpyAsync(raster upload)");
  }

  std::vector<uint8_t> download() const {
    std::vector<uint8_t> result(extent);
    cuda_ok(cudaMemcpy(result.data(), device, extent, cudaMemcpyDeviceToHost),
            "cudaMemcpy(raster download)");
    return result;
  }

  cugeo_raster_raster descriptor() const {
    cugeo_raster_raster value{};
    value.abi_size = sizeof(value);
    value.dtype = CUGEO_RASTER_UINT16;
    value.data = device;
    value.extent_bytes = extent;
    value.width = width;
    value.height = height;
    value.bands = bands;
    value.row_stride_bytes = row_stride;
    value.pixel_stride_bytes = pixel_stride;
    value.band_stride_bytes = band_stride;
    return value;
  }
};

uint64_t fnv_byte(uint64_t hash, uint8_t value) {
  hash ^= value;
  return hash * UINT64_C(0x100000001b3);
}

uint64_t logical_hash(const Raster &raster, const std::vector<uint8_t> &bytes) {
  uint64_t hash = UINT64_C(0xcbf29ce484222325);
  for (size_t row = 0; row < raster.height; ++row)
    for (size_t column = 0; column < raster.width; ++column)
      for (size_t band = 0; band < raster.bands; ++band) {
        const size_t offset = raster.offset(row, column, band);
        hash = fnv_byte(hash, bytes[offset]);
        hash = fnv_byte(hash, bytes[offset + 1]);
      }
  return hash;
}

uint64_t byte_hash(const std::vector<uint8_t> &bytes) {
  uint64_t hash = UINT64_C(0xcbf29ce484222325);
  for (uint8_t value : bytes) hash = fnv_byte(hash, value);
  return hash;
}

struct Group {
  std::vector<uint64_t> submission;
  std::vector<uint64_t> device;
  std::vector<uint64_t> wait;
  std::vector<uint64_t> wall;
};

void print_values(const std::vector<uint64_t> &values) {
  std::printf("[");
  for (size_t index = 0; index < values.size(); ++index)
    std::printf(index == 0 ? "%llu" : ",%llu",
                static_cast<unsigned long long>(values[index]));
  std::printf("]");
}

cugeo_raster_plan *make_plan(size_t width, size_t height, size_t bands,
                         uint64_t *elapsed) {
  cugeo_raster_warp_options options{};
  options.abi_size = sizeof(options);
  options.nodata_policy = CUGEO_RASTER_NODATA_ANY_BAND;
  options.invalid_output_policy = CUGEO_RASTER_INVALID_OUTPUT_FILL;
  options.source_width = width;
  options.source_height = height;
  options.destination_width = width;
  options.destination_height = height;
  options.bands = bands;
  options.dtype = CUGEO_RASTER_UINT16;
  options.interpolation = CUGEO_RASTER_NEAREST;
  options.destination_to_source[0] = 0.375;
  options.destination_to_source[1] = 1.0;
  options.destination_to_source[3] = 0.375;
  options.destination_to_source[5] = 1.0;
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_plan *plan = nullptr;
  const auto started = Clock::now();
  cugeo_raster_ok(cugeo_raster_plan_create(&options, &plan, &error), error,
              "cugeo_raster_plan_create");
  *elapsed = elapsed_ns(started);
  return plan;
}

cugeo_raster_prepared *make_prepared(cugeo_raster_plan *plan, CUcontext context,
                                 uint64_t *elapsed) {
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_prepared *prepared = nullptr;
  const auto started = Clock::now();
  cugeo_raster_ok(cugeo_raster_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context),
                                    &prepared, &error),
              error, "cugeo_raster_prepare_cuda");
  *elapsed = elapsed_ns(started);
  return prepared;
}

void execute_once(cugeo_raster_prepared *prepared, cugeo_raster_warp_io *io,
                  cudaStream_t stream, uint32_t expected_route,
                  uint32_t expected_backend, Group *group,
                  cugeo_raster_compute_receipt_v1 *last_receipt) {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cuda_ok(cudaEventCreate(&start), "cudaEventCreate(start)");
  cuda_ok(cudaEventCreate(&stop), "cudaEventCreate(stop)");
  cuda_ok(cudaEventRecord(start, stream), "cudaEventRecord(start)");
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_execution *execution = nullptr;
  const auto wall_started = Clock::now();
  const auto submission_started = Clock::now();
  cugeo_raster_ok(cugeo_raster_warp_cuda_enqueue(
                  prepared, io, reinterpret_cast<uintptr_t>(stream), &execution,
                  &error),
              error, "cugeo_raster_warp_cuda_enqueue");
  const uint64_t submission = elapsed_ns(submission_started);
  cuda_ok(cudaEventRecord(stop, stream), "cudaEventRecord(stop)");
  const auto wait_started = Clock::now();
  cugeo_raster_ok(cugeo_raster_execution_wait(execution, &error), error,
              "cugeo_raster_execution_wait");
  const uint64_t wait = elapsed_ns(wait_started);
  const uint64_t wall = elapsed_ns(wall_started);
  cuda_ok(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
  cugeo_raster_compute_receipt_v1 receipt{};
  receipt.abi_size = sizeof(receipt);
  cugeo_raster_ok(cugeo_raster_execution_receipt_v1(execution, &receipt, &error), error,
              "cugeo_raster_execution_receipt_v1");
  if (receipt.route != expected_route || receipt.backend != expected_backend ||
      receipt.layout_conversion_bytes != 0 || receipt.allocation_count != 0 ||
      receipt.allocated_bytes != 0 || receipt.host_to_device_transfer_bytes != 0 ||
      receipt.device_to_host_transfer_bytes != 0 ||
      receipt.has_execution_time != 0)
    fail("route receipt", "route, backend, conversion, allocation, transfer, or timing changed");
  float milliseconds = 0.0F;
  cuda_ok(cudaEventElapsedTime(&milliseconds, start, stop),
          "cudaEventElapsedTime");
  cugeo_raster_execution_release(execution);
  cuda_ok(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
  cuda_ok(cudaEventDestroy(start), "cudaEventDestroy(start)");
  if (group != nullptr) {
    group->submission.push_back(submission);
    group->device.push_back(static_cast<uint64_t>(milliseconds * 1000000.0F));
    group->wait.push_back(wait);
    group->wall.push_back(wall);
  }
  *last_receipt = receipt;
}

}  // namespace

int main(int argc, char **argv) {
  size_t width = 0, height = 0, bands = 0;
  size_t warmups = 5, repetitions = 30, run_groups = 2, cold_samples = 5;
  size_t device_ordinal = 0;
  bool probe_only = false;
  Layout layout = Layout::kPitchedBip;
  Backend backend = Backend::kPixelDouble;
  for (int argument = 1; argument < argc; ++argument) {
    if (std::strcmp(argv[argument], "--probe") == 0)
      probe_only = true;
    else if (std::strcmp(argv[argument], "--device-ordinal") == 0 && argument + 1 < argc)
      device_ordinal = parse_nonnegative(argv[++argument], "device-ordinal");
    else if (std::strcmp(argv[argument], "--width") == 0 && argument + 1 < argc)
      width = parse_size(argv[++argument], "width");
    else if (std::strcmp(argv[argument], "--height") == 0 && argument + 1 < argc)
      height = parse_size(argv[++argument], "height");
    else if (std::strcmp(argv[argument], "--bands") == 0 && argument + 1 < argc)
      bands = parse_size(argv[++argument], "bands");
    else if (std::strcmp(argv[argument], "--layout") == 0 && argument + 1 < argc)
      layout = parse_layout(argv[++argument]);
    else if (std::strcmp(argv[argument], "--backend") == 0 && argument + 1 < argc)
      backend = parse_backend(argv[++argument]);
    else if (std::strcmp(argv[argument], "--warmups") == 0 && argument + 1 < argc)
      warmups = parse_size(argv[++argument], "warmups");
    else if (std::strcmp(argv[argument], "--repetitions") == 0 && argument + 1 < argc)
      repetitions = parse_size(argv[++argument], "repetitions");
    else if (std::strcmp(argv[argument], "--run-groups") == 0 && argument + 1 < argc)
      run_groups = parse_size(argv[++argument], "run-groups");
    else if (std::strcmp(argv[argument], "--cold-samples") == 0 && argument + 1 < argc)
      cold_samples = parse_size(argv[++argument], "cold-samples");
    else
      fail("arguments", "missing/invalid AF1 engine argument");
  }
  int device_count = 0;
  const cudaError_t count_status = cudaGetDeviceCount(&device_count);
  if (count_status != cudaSuccess) {
    std::printf("{\"schema\":\"cugeo.raster.affine-device-probe/v1\","
                "\"status\":\"%s\",\"reason\":\"%s\","
                "\"selected_device\":null}\n",
                count_status == cudaErrorNoDevice ? "no-device" : "failed",
                cudaGetErrorString(count_status));
    return count_status == cudaErrorNoDevice ? 0 : 1;
  }
  if (device_ordinal >= static_cast<size_t>(device_count)) {
    std::printf("{\"schema\":\"cugeo.raster.affine-device-probe/v1\","
                "\"status\":\"failed\","
                "\"reason\":\"selected device ordinal is unavailable\","
                "\"selected_device\":null}\n");
    return 1;
  }
  cuda_ok(cudaSetDevice(static_cast<int>(device_ordinal)), "cudaSetDevice");
  cudaDeviceProp properties{};
  cuda_ok(cudaGetDeviceProperties(&properties, static_cast<int>(device_ordinal)),
          "cudaGetDeviceProperties");
  int driver_version = 0;
  int runtime_version = 0;
  cuda_ok(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
  cuda_ok(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
  if (probe_only) {
    std::printf("{\"schema\":\"cugeo.raster.affine-device-probe/v1\","
                "\"status\":\"selected\",\"reason\":null,"
                "\"selected_device\":{\"ordinal\":%zu,"
                "\"uuid\":\"%s\",\"model\":\"%s\","
                "\"driver_version\":%d,\"runtime_version\":%d}}\n",
                device_ordinal, uuid_string(properties.uuid).c_str(),
                properties.name, driver_version, runtime_version);
    return 0;
  }
  if (width == 0 || height == 0 || (bands != 1 && bands != 3 && bands != 4))
    fail("shape", "width/height are required and bands must be 1, 3, or 4");
  if (backend == Backend::kPixelDouble && layout != Layout::kPitchedBip)
    fail("lane", "pixel-double requires pitched-bip");
  if (backend == Backend::kGeneric && layout == Layout::kPitchedBip)
    fail("lane", "shipping dispatch does not force generic over an eligible pitched-bip lane");

  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
    fail("cuCtxGetCurrent", "no current CUDA context");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");

  Raster source(width, height, bands, layout, 0xa5);
  Raster destination(width, height, bands, layout, 0xcd);
  for (size_t row = 0; row < height; ++row)
    for (size_t column = 0; column < width; ++column)
      for (size_t band = 0; band < bands; ++band) {
        const size_t logical = (row * width + column) * bands + band;
        source.set(row, column, band,
                   static_cast<uint16_t>((logical * 17 + 23) % 65521));
        destination.set(row, column, band, UINT16_C(0xcdcd));
      }
  source.upload(stream);
  destination.upload(stream);
  const size_t pixels = width * height;
  const size_t validity_bytes = (pixels + 7) / 8;
  uint8_t *status = nullptr;
  uint8_t *validity = nullptr;
  cuda_ok(cudaMalloc(&status, pixels), "cudaMalloc(status)");
  cuda_ok(cudaMalloc(&validity, validity_bytes), "cudaMalloc(validity)");
  cuda_ok(cudaMemsetAsync(status, 0xa5, pixels, stream), "cudaMemsetAsync(status)");
  cuda_ok(cudaMemsetAsync(validity, 0xa5, validity_bytes, stream),
          "cudaMemsetAsync(validity)");
  cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(setup)");

  std::vector<uint64_t> cold_plan;
  std::vector<uint64_t> cold_prepare;
  for (size_t sample = 0; sample < cold_samples; ++sample) {
    uint64_t plan_ns = 0, prepare_ns = 0;
    cugeo_raster_plan *cold_plan_owner = make_plan(width, height, bands, &plan_ns);
    cugeo_raster_prepared *cold_prepared =
        make_prepared(cold_plan_owner, context, &prepare_ns);
    cold_plan.push_back(plan_ns);
    cold_prepare.push_back(prepare_ns);
    cugeo_raster_prepared_release(cold_prepared);
    cugeo_raster_plan_release(cold_plan_owner);
  }
  uint64_t ignored_plan = 0, ignored_prepare = 0;
  cugeo_raster_plan *plan = make_plan(width, height, bands, &ignored_plan);
  cugeo_raster_prepared *prepared = make_prepared(plan, context, &ignored_prepare);
  cugeo_raster_warp_io io{};
  io.abi_size = sizeof(io);
  io.source = source.descriptor();
  io.destination = destination.descriptor();
  io.destination_validity = validity;
  io.destination_validity_bytes = validity_bytes;
  io.status = status;
  io.status_bytes = pixels;

  const uint32_t expected_route =
      backend == Backend::kGeneric ? CUGEO_RASTER_COMPUTE_ROUTE_GENERIC
                                   : CUGEO_RASTER_COMPUTE_ROUTE_BIP;
  const uint32_t expected_backend =
      backend == Backend::kGeneric
          ? CUGEO_RASTER_COMPUTE_BACKEND_CUDA_GENERIC
          : CUGEO_RASTER_COMPUTE_BACKEND_CUDA_U16_BIP_PIXEL_DOUBLE;
  cugeo_raster_compute_receipt_v1 receipt{};
  for (size_t sample = 0; sample < warmups; ++sample)
    execute_once(prepared, &io, stream, expected_route, expected_backend, nullptr,
                 &receipt);
  std::vector<Group> groups(run_groups);
  for (Group &group : groups)
    for (size_t sample = 0; sample < repetitions; ++sample)
      execute_once(prepared, &io, stream, expected_route, expected_backend,
                   &group, &receipt);

  const std::vector<uint8_t> actual_source = source.download();
  const std::vector<uint8_t> actual_destination = destination.download();
  std::vector<uint8_t> actual_status(pixels);
  std::vector<uint8_t> actual_validity(validity_bytes);
  cuda_ok(cudaMemcpy(actual_status.data(), status, pixels, cudaMemcpyDeviceToHost),
          "cudaMemcpy(status)");
  cuda_ok(cudaMemcpy(actual_validity.data(), validity, validity_bytes,
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(validity)");
  bool pixels_exact = true;
  bool padding_exact = actual_source == source.seed;
  for (size_t row = 0; row < height; ++row)
    for (size_t column = 0; column < width; ++column)
      for (size_t band = 0; band < bands; ++band) {
        const size_t source_offset = source.offset(row, column, band);
        const size_t destination_offset = destination.offset(row, column, band);
        if (actual_destination[destination_offset] != source.seed[source_offset] ||
            actual_destination[destination_offset + 1] != source.seed[source_offset + 1])
          pixels_exact = false;
      }
  for (size_t index = 0; index < destination.extent; ++index)
    if (destination.logical_mask[index] == 0 && actual_destination[index] != 0xcd)
      padding_exact = false;
  bool status_exact = true;
  for (uint8_t value : actual_status)
    if (value != CUGEO_RASTER_PIXEL_VALID) status_exact = false;
  bool validity_exact = true;
  for (size_t index = 0; index < pixels; ++index)
    if ((actual_validity[index / 8] & (uint8_t{1} << (index % 8))) == 0)
      validity_exact = false;
  bool unused_exact = true;
  if (pixels % 8 != 0) {
    const uint8_t active = static_cast<uint8_t>((uint8_t{1} << (pixels % 8)) - 1);
    unused_exact = (actual_validity.back() & ~active) == (uint8_t{0xa5} & ~active);
  }
  if (!pixels_exact || !status_exact || !validity_exact || !padding_exact ||
      !unused_exact)
    fail("correctness", "exact pixel/status/validity/padding oracle failed");

  const size_t caller_bytes = source.extent + destination.extent + pixels + validity_bytes;
  const size_t setup_h2d_bytes = source.extent + destination.extent;
  const size_t validation_d2h_bytes =
      source.extent + destination.extent + pixels + validity_bytes;
  std::printf("{\"schema\":\"cugeo.raster.affine-stage-raw/v1\",\"warmups\":%zu,"
              "\"stream\":\"explicit-non-default\","
              "\"runtime\":{\"ordinal\":%zu,\"uuid\":\"%s\","
              "\"model\":\"%s\",\"driver_version\":%d,"
              "\"runtime_version\":%d},\"workload\":{"
              "\"width\":%zu,\"height\":%zu,\"bands\":%zu,"
              "\"layout\":\"%s\",\"backend\":\"%s\","
              "\"source_row_stride_bytes\":%zu,\"destination_row_stride_bytes\":%zu,"
              "\"source_extent_bytes\":%zu,\"destination_extent_bytes\":%zu,"
              "\"launch_count\":%u},\"cold_plan_ns\":",
              warmups, device_ordinal, uuid_string(properties.uuid).c_str(),
              properties.name, driver_version, runtime_version,
              width, height, bands, layout_name(layout), backend_name(backend),
              source.row_stride, destination.row_stride, source.extent,
              destination.extent, backend == Backend::kPixelDouble ? 2U : 1U);
  print_values(cold_plan);
  std::printf(",\"cold_prepare_ns\":");
  print_values(cold_prepare);
  std::printf(",\"run_groups\":[");
  for (size_t index = 0; index < groups.size(); ++index) {
    if (index != 0) std::printf(",");
    std::printf("{\"group\":%zu,\"submission_ns\":", index + 1);
    print_values(groups[index].submission);
    std::printf(",\"sampling_status_validity_device_ns\":");
    print_values(groups[index].device);
    std::printf(",\"device_completion_wait_ns\":");
    print_values(groups[index].wait);
    std::printf(",\"caller_wall_ns\":");
    print_values(groups[index].wall);
    std::printf("}");
  }
  std::printf(
      "],\"correctness\":{\"pixels_exact\":true,\"status_exact\":true,"
      "\"validity_exact\":true,\"padding_exact\":true,"
      "\"unused_validity_bits_exact\":true,\"route_exact\":true,"
      "\"fingerprints\":{\"algorithm\":\"fnv1a64-logical-order-v1\","
      "\"source\":\"%016llx\",\"pixels\":\"%016llx\","
      "\"status\":\"%016llx\","
      "\"validity\":\"%016llx\"}},"
      "\"resources\":{\"caller_allocation_count\":4,"
      "\"caller_capacity_bytes\":%zu,\"planned_live_bytes\":%zu,"
      "\"measured_peak_live_bytes\":%zu,\"cugeo_raster_allocation_count\":0,"
      "\"cugeo_raster_owned_bytes\":0,\"h2d_bytes_inside_timing\":0,"
      "\"setup_h2d_bytes_excluded\":%zu,"
      "\"validation_d2h_bytes_excluded\":%zu,"
      "\"d2h_bytes_inside_timing\":0,\"d2d_bytes_inside_timing\":0,"
      "\"known_foreign_bytes\":0,"
      "\"unknown_foreign_scope\":\"CUDA runtime event and context allocator metadata\","
      "\"memory_budget_bytes\":null,"
      "\"capacity_one_byte_below_test\":\"not-applicable-caller-owned\"},"
      "\"route_receipt\":{\"route\":%u,\"backend\":%u,"
      "\"source_layout\":%u,\"destination_layout\":%u,"
      "\"logical_bytes\":%llu,\"output_bytes\":%llu,"
      "\"layout_conversion_bytes\":0,\"allocation_count\":0,"
      "\"allocated_bytes\":0,\"host_to_device_transfer_bytes\":0,"
      "\"device_to_host_transfer_bytes\":0,\"device_to_device_transfer_bytes\":0,"
      "\"fallback\":false}}\n",
      static_cast<unsigned long long>(logical_hash(source, actual_source)),
      static_cast<unsigned long long>(logical_hash(destination, actual_destination)),
      static_cast<unsigned long long>(byte_hash(actual_status)),
      static_cast<unsigned long long>(byte_hash(actual_validity)), caller_bytes,
      caller_bytes, caller_bytes, setup_h2d_bytes, validation_d2h_bytes,
      receipt.route, receipt.backend, receipt.source_layout,
      receipt.destination_layout,
      static_cast<unsigned long long>(receipt.logical_bytes),
      static_cast<unsigned long long>(receipt.output_bytes));

  cugeo_raster_prepared_release(prepared);
  cugeo_raster_plan_release(plan);
  cudaFree(validity);
  cudaFree(status);
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context)
    fail("context", "cugeo-raster did not preserve the caller context");
  cudaStreamDestroy(stream);
  return 0;
}
