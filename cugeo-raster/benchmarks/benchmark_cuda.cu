// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Focused compute-only benchmark for the owned CUDA affine sampler.
#include "cugeo/raster/raster.h"
#include "kernels/cuda/npp.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

enum class RasterLayout { kBip, kBil, kBsq };

const char *layout_name(RasterLayout layout) {
  switch (layout) {
    case RasterLayout::kBip:
      return "bip";
    case RasterLayout::kBil:
      return "bil";
    case RasterLayout::kBsq:
      return "bsq";
  }
  return "unknown";
}

cugeo_raster_layout_detail layout_detail(RasterLayout layout) {
  switch (layout) {
    case RasterLayout::kBip:
      return CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BIP;
    case RasterLayout::kBil:
      return CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BIL;
    case RasterLayout::kBsq:
      return CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BSQ;
  }
  return CUGEO_RASTER_LAYOUT_DETAIL_UNKNOWN;
}

cugeo_raster_compute_route compute_route(RasterLayout layout) {
  switch (layout) {
    case RasterLayout::kBip:
      return CUGEO_RASTER_COMPUTE_ROUTE_BIP;
    case RasterLayout::kBil:
      return CUGEO_RASTER_COMPUTE_ROUTE_GENERIC;
    case RasterLayout::kBsq:
      return CUGEO_RASTER_COMPUTE_ROUTE_GENERIC;
  }
  return CUGEO_RASTER_COMPUTE_ROUTE_GENERIC;
}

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

cugeo_raster_raster raster(void *data, size_t bytes, size_t width, size_t height,
                       size_t bands, RasterLayout layout) {
  cugeo_raster_raster result{};
  result.abi_size = sizeof(result);
  result.dtype = CUGEO_RASTER_UINT16;
  result.data = data;
  result.extent_bytes = bytes;
  result.width = width;
  result.height = height;
  result.bands = bands;
  if (layout == RasterLayout::kBip) {
    result.band_stride_bytes = sizeof(uint16_t);
    result.pixel_stride_bytes = bands * result.band_stride_bytes;
    result.row_stride_bytes = width * result.pixel_stride_bytes;
  } else if (layout == RasterLayout::kBsq) {
    result.pixel_stride_bytes = sizeof(uint16_t);
    result.row_stride_bytes = width * result.pixel_stride_bytes;
    result.band_stride_bytes = height * result.row_stride_bytes;
  } else {
    result.pixel_stride_bytes = sizeof(uint16_t);
    result.band_stride_bytes = width * result.pixel_stride_bytes;
    result.row_stride_bytes = bands * result.band_stride_bytes;
  }
  return result;
}

size_t value_index(RasterLayout layout, size_t row, size_t column,
                   size_t band, size_t width, size_t height, size_t bands) {
  if (layout == RasterLayout::kBip)
    return (row * width + column) * bands + band;
  if (layout == RasterLayout::kBil)
    return (row * bands + band) * width + column;
  return band * width * height + row * width + column;
}

RasterLayout parse_layout(const char *name) {
  if (std::strcmp(name, "bip") == 0) return RasterLayout::kBip;
  if (std::strcmp(name, "bil") == 0) return RasterLayout::kBil;
  if (std::strcmp(name, "bsq") == 0) return RasterLayout::kBsq;
  fail("layout", "must be bip, bil, or bsq");
}

size_t parse_size(const char *value, const char *name) {
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || *end != '\0' || parsed == 0) fail(name, "must be positive");
  return static_cast<size_t>(parsed);
}

double parse_double(const char *value, const char *name) {
  char *end = nullptr;
  const double parsed = std::strtod(value, &end);
  if (end == value || *end != '\0' || !std::isfinite(parsed))
    fail(name, "must be finite");
  return parsed;
}

uint64_t fnv1a64(const void *data, size_t bytes) {
  const auto *cursor = static_cast<const uint8_t *>(data);
  uint64_t hash = UINT64_C(0xcbf29ce484222325);
  for (size_t index = 0; index < bytes; ++index) {
    hash ^= cursor[index];
    hash *= UINT64_C(0x100000001b3);
  }
  return hash;
}

}  // namespace

int main(int argc, char **argv) {
  size_t width = 4096;
  size_t height = 4096;
  size_t iterations = 20;
  bool validity = false;
  bool source_validity = false;
  bool npp = false;
  bool shift_one = false;
  bool fractional = false;
  RasterLayout source_layout = RasterLayout::kBip;
  RasterLayout destination_layout = RasterLayout::kBip;
  bool destination_layout_set = false;
  bool custom_offset_set = false;
  double custom_offset = 0.0;
  uint32_t interpolation = CUGEO_RASTER_BILINEAR;
  for (int argument = 1; argument < argc; ++argument) {
    if (std::strcmp(argv[argument], "--width") == 0 && argument + 1 < argc)
      width = parse_size(argv[++argument], "width");
    else if (std::strcmp(argv[argument], "--height") == 0 && argument + 1 < argc)
      height = parse_size(argv[++argument], "height");
    else if (std::strcmp(argv[argument], "--iterations") == 0 &&
             argument + 1 < argc)
      iterations = parse_size(argv[++argument], "iterations");
    else if (std::strcmp(argv[argument], "--validity") == 0)
      validity = true;
    else if (std::strcmp(argv[argument], "--source-validity") == 0)
      source_validity = true;
    else if (std::strcmp(argv[argument], "--nearest") == 0)
      interpolation = CUGEO_RASTER_NEAREST;
    else if (std::strcmp(argv[argument], "--npp") == 0)
      npp = true;
    else if (std::strcmp(argv[argument], "--shift-one") == 0)
      shift_one = true;
    else if (std::strcmp(argv[argument], "--fractional") == 0)
      fractional = true;
    else if (std::strcmp(argv[argument], "--layout") == 0 &&
             argument + 1 < argc) {
      source_layout = parse_layout(argv[++argument]);
      if (!destination_layout_set) destination_layout = source_layout;
    } else if (std::strcmp(argv[argument], "--destination-layout") == 0 &&
               argument + 1 < argc) {
      destination_layout = parse_layout(argv[++argument]);
      destination_layout_set = true;
    }
    else if (std::strcmp(argv[argument], "--offset") == 0 &&
             argument + 1 < argc) {
      custom_offset = parse_double(argv[++argument], "offset");
      custom_offset_set = true;
    }
    else
      fail("arguments",
           "usage: benchmark_cuda [--width N] [--height N] [--iterations N] "
           "[--validity] [--source-validity] [--nearest] [--npp] "
           "[--shift-one] [--fractional] [--offset X] "
           "[--layout bip|bil|bsq] [--destination-layout bip|bil|bsq]");
  }
  if (static_cast<int>(shift_one) + static_cast<int>(fractional) +
          static_cast<int>(custom_offset_set) >
      1)
    fail("arguments", "choose at most one affine offset");
  if (npp && (validity || source_validity))
    fail("arguments", "NPP does not implement the validity contract");
  if (npp && (source_layout != RasterLayout::kBip ||
              destination_layout != RasterLayout::kBip))
    fail("arguments", "NPP benchmark requires BIP source and destination");
  if ((shift_one || fractional || custom_offset_set) && validity)
    fail("arguments", "offset validity is not part of this benchmark case");

  constexpr size_t bands = 3;
  const size_t pixels = width * height;
  const size_t values = pixels * bands;
  const size_t raster_bytes = values * sizeof(uint16_t);
  const size_t validity_bytes = (pixels + 7) / 8;
  std::vector<uint16_t> source(values);
  for (size_t row = 0; row < height; ++row)
    for (size_t column = 0; column < width; ++column)
      for (size_t band = 0; band < bands; ++band) {
        const size_t logical = (row * width + column) * bands + band;
        source[value_index(source_layout, row, column, band, width, height,
                           bands)] =
            static_cast<uint16_t>((logical * 17 + 23) % 65521);
      }

  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
    fail("cuCtxGetCurrent", "no current CUDA context");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");
  uint16_t *device_source = nullptr;
  uint16_t *device_destination = nullptr;
  uint8_t *device_status = nullptr;
  uint8_t *device_validity = nullptr;
  uint8_t *device_source_validity = nullptr;
  cuda_ok(cudaMalloc(&device_source, raster_bytes), "cudaMalloc(source)");
  cuda_ok(cudaMalloc(&device_destination, raster_bytes),
          "cudaMalloc(destination)");
  if (!npp)
    cuda_ok(cudaMalloc(&device_status, pixels), "cudaMalloc(status)");
  if (validity)
    cuda_ok(cudaMalloc(&device_validity, validity_bytes),
            "cudaMalloc(validity)");
  if (source_validity)
    cuda_ok(cudaMalloc(&device_source_validity, validity_bytes),
            "cudaMalloc(source validity)");
  cuda_ok(cudaMemcpyAsync(device_source, source.data(), raster_bytes,
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync(source)");
  cuda_ok(cudaMemsetAsync(device_destination, 0, raster_bytes, stream),
          "cudaMemsetAsync(destination)");
  if (validity)
    cuda_ok(cudaMemsetAsync(device_validity, 0xa5, validity_bytes, stream),
            "cudaMemsetAsync(validity)");
  if (source_validity)
    cuda_ok(cudaMemsetAsync(device_source_validity, 0xff, validity_bytes, stream),
            "cudaMemsetAsync(source validity)");
  cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(setup)");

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
  options.interpolation = interpolation;
  const double offset = custom_offset_set
                            ? custom_offset
                            : (shift_one ? 1.0 : (fractional ? 0.25 : 0.0));
  options.destination_to_source[0] = offset;
  options.destination_to_source[1] = 1.0;
  options.destination_to_source[3] = offset;
  options.destination_to_source[5] = 1.0;
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_plan *plan = nullptr;
  cugeo_raster_ok(cugeo_raster_plan_create(&options, &plan, &error), error,
              "cugeo_raster_plan_create");
  cugeo_raster_prepared *prepared = nullptr;
  if (!npp)
    cugeo_raster_ok(cugeo_raster_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context),
                                      &prepared, &error),
                error, "cugeo_raster_prepare_cuda");
  cugeo_raster_warp_io io{};
  io.abi_size = sizeof(io);
  io.source =
      raster(device_source, raster_bytes, width, height, bands, source_layout);
  io.destination = raster(device_destination, raster_bytes, width, height,
                          bands, destination_layout);
  io.source_validity = device_source_validity;
  io.source_validity_bytes = source_validity ? validity_bytes : 0;
  io.destination_validity = device_validity;
  io.destination_validity_bytes = validity ? validity_bytes : 0;
  io.status = device_status;
  io.status_bytes = pixels;

  cugeo_raster_compute_receipt_v1 route_receipt{};
  route_receipt.abi_size = sizeof(route_receipt);
  for (int warmup = 0; warmup < 3; ++warmup) {
    if (npp) {
      const int result = cugeo_raster_npp_affine_u16(
          device_source, width, height, width * bands * sizeof(uint16_t),
          device_destination, width, height,
          width * bands * sizeof(uint16_t), bands,
          options.destination_to_source, interpolation,
          reinterpret_cast<uintptr_t>(stream));
      if (result != 0) fail("cugeo_raster_npp_affine_u16(warmup)", "NPP failed");
      cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(NPP warmup)");
    } else {
      cugeo_raster_execution *execution = nullptr;
      cugeo_raster_ok(cugeo_raster_warp_cuda_enqueue(
                      prepared, &io, reinterpret_cast<uintptr_t>(stream),
                      &execution, &error),
                  error, "cugeo_raster_warp_cuda_enqueue(warmup)");
      cugeo_raster_compute_receipt_v1 receipt{};
      receipt.abi_size = sizeof(receipt);
      cugeo_raster_ok(cugeo_raster_execution_receipt_v1(execution, &receipt, &error),
                  error, "cugeo_raster_execution_receipt_v1(warmup)");
      if (receipt.source_layout != layout_detail(source_layout) ||
          receipt.destination_layout != layout_detail(destination_layout) ||
          receipt.layout_conversion_bytes != 0)
        fail("compute receipt", "layout or conversion accounting differs");
      route_receipt = receipt;
      cugeo_raster_ok(cugeo_raster_execution_wait(execution, &error), error,
                  "cugeo_raster_execution_wait(warmup)");
      cugeo_raster_execution_release(execution);
    }
  }

  cudaEvent_t start = nullptr, stop = nullptr;
  cuda_ok(cudaEventCreate(&start), "cudaEventCreate(start)");
  cuda_ok(cudaEventCreate(&stop), "cudaEventCreate(stop)");
  std::vector<cugeo_raster_execution *> executions(npp ? 0 : iterations);
  const auto host_start = std::chrono::steady_clock::now();
  cuda_ok(cudaEventRecord(start, stream), "cudaEventRecord(start)");
  for (size_t iteration = 0; iteration < iterations; ++iteration) {
    if (npp) {
      const int result = cugeo_raster_npp_affine_u16(
          device_source, width, height, width * bands * sizeof(uint16_t),
          device_destination, width, height,
          width * bands * sizeof(uint16_t), bands,
          options.destination_to_source, interpolation,
          reinterpret_cast<uintptr_t>(stream));
      if (result != 0) fail("cugeo_raster_npp_affine_u16(measured)", "NPP failed");
    } else {
      cugeo_raster_ok(cugeo_raster_warp_cuda_enqueue(
                      prepared, &io, reinterpret_cast<uintptr_t>(stream),
                      &executions[iteration], &error),
                  error, "cugeo_raster_warp_cuda_enqueue(measured)");
    }
  }
  cuda_ok(cudaEventRecord(stop, stream), "cudaEventRecord(stop)");
  const auto host_submitted = std::chrono::steady_clock::now();
  cuda_ok(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
  const auto host_complete = std::chrono::steady_clock::now();
  float elapsed_ms = 0.0f;
  cuda_ok(cudaEventElapsedTime(&elapsed_ms, start, stop),
          "cudaEventElapsedTime");
  for (cugeo_raster_execution *execution : executions)
    cugeo_raster_execution_release(execution);

  std::vector<uint16_t> destination(values);
  std::vector<uint8_t> status(npp ? 0 : pixels);
  std::vector<uint8_t> result_validity(validity ? validity_bytes : 0);
  cuda_ok(cudaMemcpy(destination.data(), device_destination, raster_bytes,
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(destination)");
  if (!npp)
    cuda_ok(cudaMemcpy(status.data(), device_status, pixels,
                       cudaMemcpyDeviceToHost),
            "cudaMemcpy(status)");
  if (validity)
    cuda_ok(cudaMemcpy(result_validity.data(), device_validity, validity_bytes,
                       cudaMemcpyDeviceToHost),
            "cudaMemcpy(validity)");
  std::vector<uint16_t> expected(values, 0);
  std::vector<uint8_t> expected_status(pixels, CUGEO_RASTER_PIXEL_OUTSIDE_SOURCE);
  for (size_t row = 0; row < height; ++row) {
    for (size_t column = 0; column < width; ++column) {
      const size_t destination_pixel = row * width + column;
      if (interpolation == CUGEO_RASTER_NEAREST) {
        const size_t source_column =
            static_cast<size_t>(std::floor(column + 0.5 + offset));
        const size_t source_row =
            static_cast<size_t>(std::floor(row + 0.5 + offset));
        if (source_column >= width || source_row >= height) continue;
        for (size_t band = 0; band < bands; ++band)
          expected[value_index(destination_layout, row, column, band, width,
                               height, bands)] =
              source[value_index(source_layout, source_row, source_column,
                                 band, width, height, bands)];
      } else {
        const double index_x = static_cast<double>(column) + offset;
        const double index_y = static_cast<double>(row) + offset;
        if (index_x < 0.0 || index_y < 0.0 ||
            index_x > static_cast<double>(width - 1) ||
            index_y > static_cast<double>(height - 1))
          continue;
        const size_t x0 = static_cast<size_t>(std::floor(index_x));
        const size_t y0 = static_cast<size_t>(std::floor(index_y));
        const double wx = index_x - static_cast<double>(x0);
        const double wy = index_y - static_cast<double>(y0);
        const size_t x1 = wx == 0.0 ? x0 : x0 + 1;
        const size_t y1 = wy == 0.0 ? y0 : y0 + 1;
        if (x1 >= width || y1 >= height) continue;
        for (size_t band = 0; band < bands; ++band) {
          const double top = source[value_index(source_layout, y0, x0, band,
                                                width, height, bands)] *
                                 (1.0 - wx) +
                             source[value_index(source_layout, y0, x1, band,
                                                width, height, bands)] * wx;
          const double bottom = source[value_index(source_layout, y1, x0, band,
                                                   width, height, bands)] *
                                    (1.0 - wx) +
                                source[value_index(source_layout, y1, x1, band,
                                                   width, height, bands)] * wx;
          const double value = top * (1.0 - wy) + bottom * wy;
          expected[value_index(destination_layout, row, column, band, width,
                               height, bands)] =
              static_cast<uint16_t>(std::nearbyint(
                  std::max(0.0, std::min(65535.0, value))));
        }
      }
      expected_status[destination_pixel] = CUGEO_RASTER_PIXEL_VALID;
    }
  }
  if (destination != expected) {
    const auto mismatch = std::mismatch(destination.begin(), destination.end(),
                                        expected.begin());
    const size_t index = static_cast<size_t>(mismatch.first - destination.begin());
    std::fprintf(stderr,
                 "correctness: sampled pixels differ at value %zu "
                 "(actual=%u expected=%u)\n",
                 index, static_cast<unsigned>(*mismatch.first),
                 static_cast<unsigned>(*mismatch.second));
    return 1;
  }
  if (!npp && status != expected_status)
    fail("correctness", "pixel status differs");
  if (validity) {
    const size_t whole_bytes = pixels / 8;
    if (!std::all_of(result_validity.begin(),
                     result_validity.begin() + whole_bytes,
                     [](uint8_t value) { return value == 0xff; }))
      fail("correctness", "validity bitmap differs");
    if (pixels % 8 != 0) {
      const uint8_t expected = static_cast<uint8_t>(
          (uint8_t{1} << (pixels % 8)) - 1 | (0xa5 & ~((uint8_t{1} << (pixels % 8)) - 1)));
      if (result_validity.back() != expected)
        fail("correctness", "unused validity bits were not preserved");
    }
  }
  if (!npp) {
    const bool identity_copy = offset == 0.0 && !source_validity &&
                               source_layout == RasterLayout::kBip &&
                               destination_layout == RasterLayout::kBip;
    const uint32_t expected_route =
        identity_copy ? CUGEO_RASTER_COMPUTE_ROUTE_IDENTITY_COPY
                      : compute_route(source_layout);
    uint32_t expected_backend = CUGEO_RASTER_COMPUTE_BACKEND_CUDA_GENERIC;
    if (identity_copy) {
      expected_backend = CUGEO_RASTER_COMPUTE_BACKEND_CUDA_MEMCPY2D;
    } else if (source_layout == RasterLayout::kBip &&
               destination_layout == RasterLayout::kBip && !source_validity &&
               offset == 0.25 && width <= 8192) {
      expected_backend = CUGEO_RASTER_COMPUTE_BACKEND_CUDA_U16_BIP_QUARTER_FLOAT;
    } else if (source_layout == RasterLayout::kBip &&
               destination_layout == RasterLayout::kBip && !source_validity &&
               interpolation == CUGEO_RASTER_NEAREST) {
      expected_backend = CUGEO_RASTER_COMPUTE_BACKEND_CUDA_U16_BIP_PIXEL_DOUBLE;
    } else if (source_layout == RasterLayout::kBip) {
      expected_backend = CUGEO_RASTER_COMPUTE_BACKEND_CUDA_BIP_SPECIALIZED;
    }
    if (route_receipt.route != expected_route ||
        route_receipt.backend != expected_backend ||
        route_receipt.copy_bytes != (identity_copy ? raster_bytes : 0) ||
        route_receipt.logical_bytes != raster_bytes ||
        route_receipt.output_bytes != raster_bytes ||
        route_receipt.allocation_count != 0 ||
        route_receipt.allocated_bytes != 0 ||
        route_receipt.host_to_device_transfer_bytes != 0 ||
        route_receipt.device_to_host_transfer_bytes != 0 ||
        route_receipt.device_to_device_transfer_bytes !=
            (identity_copy ? raster_bytes : 0) ||
        route_receipt.timing_boundary !=
            CUGEO_RASTER_COMPUTE_TIMING_CUDA_SUBMISSION ||
        route_receipt.has_execution_time != 0)
      fail("compute receipt", "route, backend, or byte accounting differs");
  }

  const double per_iteration_ms = elapsed_ms / iterations;
  const size_t output_bytes = raster_bytes + (npp ? 0 : pixels) +
                              (validity ? validity_bytes : 0);
  const double output_gb = static_cast<double>(output_bytes) / 1e9;
  const double submission_us =
      std::chrono::duration<double, std::micro>(host_submitted - host_start)
          .count() /
      iterations;
  const double wall_ms =
      std::chrono::duration<double, std::milli>(host_complete - host_start)
          .count() /
      iterations;
  std::printf(
      "{\"backend\":\"%s\",\"source_layout\":\"%s\",\"destination_layout\":\"%s\",\"compute_route\":%u,\"compute_backend\":%u,\"layout_conversion_bytes\":%llu,\"width\":%zu,\"height\":%zu,\"bands\":%zu,\"interpolation\":\"%s\","
      "\"source_validity\":%s,\"validity\":%s,\"offset\":%.2f,"
      "\"iterations\":%zu,\"device_ms\":%.6f,"
      "\"wall_ms\":%.6f,\"submission_us\":%.3f,\"output_gbps\":%.3f,"
      "\"destination_fnv1a64\":\"%016llx\"}\n",
      npp ? "npp" : "owned", layout_name(source_layout),
      layout_name(destination_layout),
      npp ? 0 : route_receipt.route, npp ? 0 : route_receipt.backend,
      static_cast<unsigned long long>(
          npp ? 0 : route_receipt.layout_conversion_bytes),
      width, height, bands,
      interpolation == CUGEO_RASTER_NEAREST ? "nearest" : "bilinear",
      source_validity ? "true" : "false", validity ? "true" : "false", offset,
      iterations, per_iteration_ms, wall_ms, submission_us,
      output_gb / (per_iteration_ms / 1000.0),
      static_cast<unsigned long long>(fnv1a64(destination.data(), raster_bytes)));

  cudaEventDestroy(stop);
  cudaEventDestroy(start);
  if (prepared) cugeo_raster_prepared_release(prepared);
  cugeo_raster_plan_release(plan);
  if (device_validity) cudaFree(device_validity);
  if (device_source_validity) cudaFree(device_source_validity);
  if (device_status) cudaFree(device_status);
  cudaFree(device_destination);
  cudaFree(device_source);
  CUcontext current_after = nullptr;
  if (cuCtxGetCurrent(&current_after) != CUDA_SUCCESS ||
      current_after != context)
    fail("cuCtxGetCurrent", "cugeo-raster did not preserve the caller context");
  cudaStreamDestroy(stream);
  return 0;
}
