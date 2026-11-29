// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/raster/raster.h"
#include "gdal_oracle.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void stage(const char *name) {
  std::fprintf(stderr, "[gpu-smoke] %s\n", name);
  std::fflush(stderr);
}

[[noreturn]] void fail(const char *operation, const char *detail) {
  std::fprintf(stderr, "%s failed: %s\n", operation, detail);
  std::exit(1);
}

void cuda_ok(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

void driver_ok(CUresult status, const char *operation) {
  if (status == CUDA_SUCCESS) return;
  const char *detail = nullptr;
  cuGetErrorString(status, &detail);
  fail(operation, detail == nullptr ? "unknown CUDA driver error" : detail);
}

void cugeo_raster_ok(cugeo_raster_error_code status, const cugeo_raster_error &error,
                 const char *operation) {
  if (status != CUGEO_RASTER_SUCCESS)
    fail(operation, error.message[0] == '\0' ? "unknown cugeo-raster error"
                                             : error.message);
}

cugeo_raster_raster raster(void *data, size_t extent, size_t width, size_t height,
                       size_t bands, cugeo_raster_dtype dtype) {
  const size_t element =
      dtype == CUGEO_RASTER_UINT8 ? 1 : dtype == CUGEO_RASTER_UINT16 ? 2 : 4;
  return {
      sizeof(cugeo_raster_raster), static_cast<uint32_t>(dtype), data, extent,
      width, height, bands,
      width * bands * element, bands * element, element,
  };
}

void check_owned_sampler(cudaStream_t stream, uintptr_t context) {
  constexpr size_t width = 5;
  constexpr size_t height = 3;
  constexpr size_t bands = 3;
  constexpr size_t item = sizeof(uint16_t);
  constexpr size_t source_row = width * bands * item + 10;
  constexpr size_t destination_row = width * bands * item + 14;
  constexpr size_t source_extent = (height - 1) * source_row +
                                   (width - 1) * bands * item +
                                   (bands - 1) * item + item;
  constexpr size_t destination_extent = (height - 1) * destination_row +
                                        (width - 1) * bands * item +
                                        (bands - 1) * item + item;
  constexpr uint16_t nodata = 65530;
  constexpr uint16_t fill = 60000;
  const size_t pixels = width * height;
  const size_t validity_bytes = (pixels + 7) / 8;
  std::vector<uint8_t> source(source_extent, 0xa5);
  auto sample_offset = [](size_t row, size_t column, size_t band,
                          size_t row_stride) {
    return row * row_stride + column * bands * item + band * item;
  };
  for (size_t row = 0; row < height; ++row)
    for (size_t column = 0; column < width; ++column)
      for (size_t band = 0; band < bands; ++band) {
        const uint16_t value = static_cast<uint16_t>(
            1 + (row * width + column) * bands + band);
        std::memcpy(source.data() + sample_offset(row, column, band, source_row),
                    &value, item);
      }
  std::memcpy(source.data() + sample_offset(0, 4, 1, source_row), &nodata,
              item);
  std::vector<uint8_t> source_after(source.size(), 0);
  std::vector<uint8_t> result(destination_extent, 0xcd);
  std::vector<uint8_t> status(width * height, 255);
  std::vector<uint8_t> source_validity(validity_bytes, 0xff);
  source_validity[6 / 8] &= static_cast<uint8_t>(~(uint8_t{1} << (6 % 8)));
  std::vector<uint8_t> validity = {0, 0x80};
  uint8_t *device_source = nullptr;
  uint8_t *device_destination = nullptr;
  uint8_t *device_status = nullptr;
  uint8_t *device_validity = nullptr;
  uint8_t *device_source_validity = nullptr;
  cuda_ok(cudaMalloc(&device_source, source.size()),
          "cudaMalloc(source)");
  cuda_ok(cudaMalloc(&device_destination, result.size()),
          "cudaMalloc(destination)");
  cuda_ok(cudaMalloc(&device_status, status.size()), "cudaMalloc(status)");
  cuda_ok(cudaMalloc(&device_validity, validity.size()),
          "cudaMalloc(validity)");
  cuda_ok(cudaMalloc(&device_source_validity, source_validity.size()),
          "cudaMalloc(source validity)");
  cuda_ok(cudaMemcpyAsync(device_source, source.data(), source.size(),
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync(source)");
  cuda_ok(cudaMemcpyAsync(device_destination, result.data(), result.size(),
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync(destination seed)");
  cuda_ok(cudaMemcpyAsync(device_validity, validity.data(), validity.size(),
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync(validity)");
  cuda_ok(cudaMemcpyAsync(device_source_validity, source_validity.data(),
                          source_validity.size(), cudaMemcpyHostToDevice,
                          stream),
          "cudaMemcpyAsync(source validity)");

  cugeo_raster_warp_options options{};
  options.nodata_policy = CUGEO_RASTER_NODATA_ANY_BAND;
  options.invalid_output_policy = CUGEO_RASTER_INVALID_OUTPUT_FILL;
  options.abi_size = sizeof(options);
  options.source_width = width;
  options.source_height = height;
  options.destination_width = width;
  options.destination_height = height;
  options.bands = bands;
  options.dtype = CUGEO_RASTER_UINT16;
  options.interpolation = CUGEO_RASTER_NEAREST;
  options.destination_to_source[1] = 1;
  options.destination_to_source[5] = 1;
  options.has_source_nodata = 1;
  options.source_nodata = nodata;
  options.output_fill = fill;
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_plan *plan = nullptr;
  cugeo_raster_ok(cugeo_raster_plan_create(&options, &plan, &error), error,
              "cugeo_raster_plan_create");
  cugeo_raster_prepared *prepared = nullptr;
  cugeo_raster_ok(cugeo_raster_prepare_cuda(plan, context, &prepared, &error), error,
              "cugeo_raster_prepare_cuda");
  cugeo_raster_warp_io io{};
  io.abi_size = sizeof(io);
  io.source = raster(device_source, source.size(), width, height, bands,
                     CUGEO_RASTER_UINT16);
  io.source.row_stride_bytes = source_row;
  io.destination = raster(device_destination, result.size(), width, height,
                          bands, CUGEO_RASTER_UINT16);
  io.destination.row_stride_bytes = destination_row;
  io.source_validity = device_source_validity;
  io.source_validity_bytes = source_validity.size();
  io.status = device_status;
  io.status_bytes = status.size();
  io.destination_validity = device_validity;
  io.destination_validity_bytes = validity.size();
  cugeo_raster_execution *execution = nullptr;
  cugeo_raster_ok(cugeo_raster_warp_cuda_enqueue(
                  prepared, &io, reinterpret_cast<uintptr_t>(stream),
                  &execution, &error),
              error, "cugeo_raster_warp_cuda_enqueue");
  cugeo_raster_compute_receipt_v1 receipt{};
  receipt.abi_size = sizeof(receipt);
  cugeo_raster_ok(cugeo_raster_execution_receipt_v1(execution, &receipt, &error), error,
              "cugeo_raster_execution_receipt_v1");
  if (receipt.source_layout != CUGEO_RASTER_LAYOUT_DETAIL_PITCHED_BIP ||
      receipt.destination_layout != CUGEO_RASTER_LAYOUT_DETAIL_PITCHED_BIP ||
      receipt.route != CUGEO_RASTER_COMPUTE_ROUTE_BIP ||
      receipt.backend != CUGEO_RASTER_COMPUTE_BACKEND_CUDA_BIP_SPECIALIZED ||
      receipt.layout_conversion_bytes != 0 || receipt.copy_bytes != 0 ||
      receipt.device_to_device_transfer_bytes != 0 ||
      receipt.allocation_count != 0 || receipt.allocated_bytes != 0)
    fail("owned CUDA sampler", "pitched-BIP receipt differs");
  int complete = 0;
  cugeo_raster_ok(cugeo_raster_execution_query(execution, &complete, &error), error,
              "cugeo_raster_execution_query");
  cugeo_raster_ok(cugeo_raster_execution_wait(execution, &error), error,
              "cugeo_raster_execution_wait");
  cugeo_raster_ok(cugeo_raster_execution_query(execution, &complete, &error), error,
              "cugeo_raster_execution_query(completed)");
  if (complete != 1)
    fail("owned CUDA sampler", "completion query remained not-ready after wait");
  cuda_ok(cudaMemcpy(result.data(), device_destination, result.size(),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(destination)");
  cuda_ok(cudaMemcpy(source_after.data(), device_source, source_after.size(),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(source after)");
  cuda_ok(cudaMemcpy(status.data(), device_status, status.size(),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(status)");
  cuda_ok(cudaMemcpy(validity.data(), device_validity, validity.size(),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(validity)");

  if (source_after != source)
    fail("owned CUDA sampler", "source pixels or padding changed");
  std::vector<bool> logical(result.size(), false);
  std::vector<uint8_t> expected_validity = {0xff, 0xff};
  for (size_t index = 0; index < pixels; ++index) {
    const bool valid = index != 4 && index != 6;
    if (status[index] !=
        (valid ? CUGEO_RASTER_PIXEL_VALID : CUGEO_RASTER_PIXEL_SOURCE_NODATA))
      fail("owned CUDA sampler", "mask/nodata status differs");
    const uint8_t mask = static_cast<uint8_t>(uint8_t{1} << (index % 8));
    if (!valid) expected_validity[index / 8] &= static_cast<uint8_t>(~mask);
    for (size_t band = 0; band < bands; ++band) {
      const size_t source_offset =
          sample_offset(index / width, index % width, band, source_row);
      const size_t destination_offset =
          sample_offset(index / width, index % width, band, destination_row);
      logical[destination_offset] = true;
      logical[destination_offset + 1] = true;
      uint16_t actual = 0;
      uint16_t expected = fill;
      std::memcpy(&actual, result.data() + destination_offset, item);
      if (valid)
        std::memcpy(&expected, source.data() + source_offset, item);
      if (actual != expected)
        fail("owned CUDA sampler", "pitched-BIP pixels differ");
    }
  }
  expected_validity.back() |= 0x80;
  if (validity != expected_validity)
    fail("owned CUDA sampler", "validity bits or preserved tail differ");
  for (size_t index = 0; index < result.size(); ++index)
    if (!logical[index] && result[index] != 0xcd)
      fail("owned CUDA sampler", "destination row padding changed");

  cugeo_raster_execution_release(execution);
  cugeo_raster_prepared_release(prepared);
  cugeo_raster_plan_release(plan);
  cuda_ok(cudaFree(device_validity), "cudaFree(validity)");
  cuda_ok(cudaFree(device_source_validity), "cudaFree(source validity)");
  cuda_ok(cudaFree(device_status), "cudaFree(status)");
  cuda_ok(cudaFree(device_destination), "cudaFree(destination)");
  cuda_ok(cudaFree(device_source), "cudaFree(source)");
}

void check_cuda_reproject(cudaStream_t stream, uintptr_t context) {
  const std::vector<uint16_t> source = {42, 43, 44};
  std::vector<uint16_t> result(source.size(), 0);
  uint16_t *device_source = nullptr;
  uint16_t *device_destination = nullptr;
  uint8_t *device_status = nullptr;
  void *scratch = nullptr;
  cuda_ok(cudaMalloc(&device_source, source.size() * sizeof(uint16_t)),
          "cudaMalloc(reproject source)");
  cuda_ok(cudaMalloc(&device_destination, result.size() * sizeof(uint16_t)),
          "cudaMalloc(reproject destination)");
  cuda_ok(cudaMalloc(&device_status, 1), "cudaMalloc(reproject status)");
  cuda_ok(cudaMemcpyAsync(device_source, source.data(),
                          source.size() * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync(reproject source)");

  cugeo_raster_reproject_options options{};
  options.nodata_policy = CUGEO_RASTER_NODATA_ANY_BAND;
  options.invalid_output_policy = CUGEO_RASTER_INVALID_OUTPUT_FILL;
  options.abi_size = sizeof(options);
  options.source_crs = "EPSG:32631";
  options.destination_crs = "EPSG:4326";
  options.dtype = CUGEO_RASTER_UINT16;
  options.interpolation = CUGEO_RASTER_NEAREST;
  options.bands = 3;
  options.output_fill = 65535;
  options.source_grid.abi_size = sizeof(cugeo_raster_grid);
  options.source_grid.width = 1;
  options.source_grid.height = 1;
  const double source_transform[6] = {499995.0, 10.0, 0.0,
                                      -5.0, 0.0, 10.0};
  std::copy(source_transform, source_transform + 6,
            options.source_grid.transform);
  options.destination_grid.abi_size = sizeof(cugeo_raster_grid);
  options.destination_grid.width = 1;
  options.destination_grid.height = 1;
  const double destination_transform[6] = {2.9995, 0.001, 0.0,
                                           -0.0005, 0.0, 0.001};
  std::copy(destination_transform, destination_transform + 6,
            options.destination_grid.transform);

  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_reproject_plan *plan = nullptr;
  cugeo_raster_ok(cugeo_raster_reproject_plan_create(&options, 0, 0, nullptr,  &plan, &error), error,
              "cugeo_raster_reproject_plan_create");
  size_t scratch_bytes = 0;
  cugeo_raster_ok(cugeo_raster_reproject_plan_cuda_scratch_bytes(
                  plan, 1, 1, &scratch_bytes, &error),
              error, "cugeo_raster_reproject_plan_cuda_scratch_bytes");
  cuda_ok(cudaMalloc(&scratch, scratch_bytes), "cudaMalloc(reproject scratch)");
  cugeo_raster_reproject_prepared *prepared = nullptr;
  cugeo_raster_ok(
      cugeo_raster_reproject_prepare_cuda(plan, context, 1, &prepared, &error),
      error, "cugeo_raster_reproject_prepare_cuda");
  cugeo_raster_warp_io io{};
  io.abi_size = sizeof(io);
  io.source = raster(device_source, source.size() * sizeof(uint16_t), 1, 1, 3,
                     CUGEO_RASTER_UINT16);
  io.destination = raster(device_destination, result.size() * sizeof(uint16_t),
                          1, 1, 3,
                          CUGEO_RASTER_UINT16);
  io.status = device_status;
  io.status_bytes = 1;
  cugeo_raster_reproject_execution *execution = nullptr;
  cugeo_raster_ok(cugeo_raster_reproject_cuda_enqueue(
                  prepared, &io, scratch, scratch_bytes,
                  reinterpret_cast<uintptr_t>(stream), &execution, &error),
              error, "cugeo_raster_reproject_cuda_enqueue");
  cugeo_raster_compute_receipt_v1 receipt{};
  receipt.abi_size = sizeof(receipt);
  cugeo_raster_ok(
      cugeo_raster_reproject_execution_receipt_v1(execution, &receipt, &error),
      error, "cugeo_raster_reproject_execution_receipt_v1");
  if (receipt.source_layout != CUGEO_RASTER_LAYOUT_DETAIL_TIGHTLY_PACKED_BIP ||
      receipt.route != CUGEO_RASTER_COMPUTE_ROUTE_BIP ||
      receipt.backend != CUGEO_RASTER_COMPUTE_BACKEND_CUDA_BIP_SPECIALIZED ||
      receipt.layout_conversion_bytes != 0 || receipt.copy_bytes != 0 ||
      receipt.device_to_device_transfer_bytes != 0 ||
      receipt.allocation_count != 0 || receipt.allocated_bytes != 0)
    fail("CUDA reprojection", "BIP specialization receipt differs");
  cugeo_raster_ok(cugeo_raster_reproject_execution_wait(execution, &error), error,
              "cugeo_raster_reproject_execution_wait");
  uint8_t status = 255;
  cuda_ok(cudaMemcpy(result.data(), device_destination,
                     result.size() * sizeof(uint16_t),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(reproject destination)");
  cuda_ok(cudaMemcpy(&status, device_status, 1, cudaMemcpyDeviceToHost),
          "cudaMemcpy(reproject status)");
  if (result != source || status != CUGEO_RASTER_PIXEL_VALID)
    fail("CUDA reprojection", "known WGS84/UTM pixel or status differs");

  cugeo_raster_reproject_execution_release(execution);
  cugeo_raster_reproject_prepared_release(prepared);
  cugeo_raster_reproject_plan_release(plan);
  cuda_ok(cudaFree(scratch), "cudaFree(reproject scratch)");
  cuda_ok(cudaFree(device_status), "cudaFree(reproject status)");
  cuda_ok(cudaFree(device_destination), "cudaFree(reproject destination)");
  cuda_ok(cudaFree(device_source), "cudaFree(reproject source)");
}

void check_nvimagecodec(const char *fixture, const char *extensions,
                        const char * /*output*/, cudaStream_t stream) {
  constexpr size_t width = 1001;
  constexpr size_t height = 1001;
  constexpr size_t bands = 3;
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  const cugeo_raster_window full{sizeof(cugeo_raster_window), 0, 0, 0, width, height};
  const std::vector<uint16_t> reference = cugeo_raster_test::gdal_read_u16(
      fixture, full.x, full.y, full.width, full.height, bands);
  uint16_t *device = nullptr;
  cuda_ok(cudaMalloc(&device, reference.size() * sizeof(uint16_t)),
          "cudaMalloc(codec full image)");
  cugeo_raster_raster device_image =
      raster(device, reference.size() * sizeof(uint16_t), width, height, bands,
             CUGEO_RASTER_UINT16);
  cugeo_raster_nvimagecodec_decode *decode = nullptr;
  stage("nvImageCodec full decode enqueue");
  cugeo_raster_ok(cugeo_raster_decode_nvimagecodec(
                  fixture, extensions, &device_image,
                  reinterpret_cast<uintptr_t>(stream), &decode, &error),
              error, "cugeo_raster_decode_nvimagecodec");
  stage("nvImageCodec full decode wait");
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_wait(decode, &error), error,
              "cugeo_raster_nvimagecodec_decode_wait");
  std::vector<uint16_t> decoded(reference.size());
  cuda_ok(cudaMemcpy(decoded.data(), device,
                     decoded.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          "cudaMemcpy(codec full image)");
  if (decoded != reference)
    fail("nvImageCodec full decode", "pixels differ from GDAL reference");
  cugeo_raster_nvimagecodec_decode_release(decode);

  const cugeo_raster_window roi{sizeof(cugeo_raster_window), 0, 10, 20, 3, 2};
  const std::vector<uint16_t> roi_reference = cugeo_raster_test::gdal_read_u16(
      fixture, roi.x, roi.y, roi.width, roi.height, bands);
  uint16_t *device_roi = nullptr;
  cuda_ok(cudaMalloc(&device_roi, roi_reference.size() * sizeof(uint16_t)),
          "cudaMalloc(codec ROI)");
  cugeo_raster_raster roi_image =
      raster(device_roi, roi_reference.size() * sizeof(uint16_t), roi.width,
             roi.height, bands, CUGEO_RASTER_UINT16);
  decode = nullptr;
  stage("nvImageCodec ROI decode enqueue");
  cugeo_raster_ok(cugeo_raster_decode_nvimagecodec_window(
                  fixture, extensions, &roi, &roi_image,
                  reinterpret_cast<uintptr_t>(stream), &decode, &error),
              error, "cugeo_raster_decode_nvimagecodec_window");
  stage("nvImageCodec ROI decode wait");
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_wait(decode, &error), error,
              "cugeo_raster_nvimagecodec_decode_wait(ROI)");
  std::vector<uint16_t> roi_decoded(roi_reference.size());
  cuda_ok(cudaMemcpy(roi_decoded.data(), device_roi,
                     roi_decoded.size() * sizeof(uint16_t),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(codec ROI)");
  if (roi_decoded != roi_reference)
    fail("nvImageCodec ROI decode", "pixels differ from GDAL reference");
  cugeo_raster_nvimagecodec_decode_release(decode);
  cuda_ok(cudaFree(device_roi), "cudaFree(codec ROI)");
  cuda_ok(cudaFree(device), "cudaFree(codec full image)");
}

void check_nvtiff(const char *fixture, cudaStream_t stream) {
  constexpr size_t width = 1001;
  constexpr size_t height = 1001;
  constexpr size_t bands = 3;
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  const cugeo_raster_window full{sizeof(cugeo_raster_window), 0, 0, 0, width, height};
  const std::vector<uint16_t> reference = cugeo_raster_test::gdal_read_u16(
      fixture, full.x, full.y, full.width, full.height, bands);
  uint16_t *device = nullptr;
  cuda_ok(cudaMalloc(&device, reference.size() * sizeof(uint16_t)),
          "cudaMalloc(nvTIFF full image)");
  cugeo_raster_raster device_image =
      raster(device, reference.size() * sizeof(uint16_t), width, height, bands,
             CUGEO_RASTER_UINT16);
  cugeo_raster_nvtiff_decode *decode = nullptr;
  cugeo_raster_ok(cugeo_raster_decode_nvtiff(
                  fixture, &device_image, reinterpret_cast<uintptr_t>(stream),
                  &decode, &error),
              error, "cugeo_raster_decode_nvtiff");
  cugeo_raster_ok(cugeo_raster_nvtiff_decode_wait(decode, &error), error,
              "cugeo_raster_nvtiff_decode_wait");
  std::vector<uint16_t> decoded(reference.size());
  cuda_ok(cudaMemcpy(decoded.data(), device,
                     decoded.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          "cudaMemcpy(nvTIFF full image)");
  if (decoded != reference)
    fail("direct nvTIFF full decode", "pixels differ from GDAL reference");
  cugeo_raster_nvtiff_decode_release(decode);
  cuda_ok(cudaFree(device), "cudaFree(nvTIFF full image)");

  const cugeo_raster_window roi{sizeof(cugeo_raster_window), 0, 10, 20, 3, 2};
  const std::vector<uint16_t> roi_reference = cugeo_raster_test::gdal_read_u16(
      fixture, roi.x, roi.y, roi.width, roi.height, bands);
  uint16_t *device_roi = nullptr;
  cuda_ok(cudaMalloc(&device_roi, roi_reference.size() * sizeof(uint16_t)),
          "cudaMalloc(nvTIFF ROI)");
  cugeo_raster_raster roi_image =
      raster(device_roi, roi_reference.size() * sizeof(uint16_t), roi.width,
             roi.height, bands, CUGEO_RASTER_UINT16);
  decode = nullptr;
  cugeo_raster_ok(cugeo_raster_decode_nvtiff_window(
                  fixture, &roi, &roi_image,
                  reinterpret_cast<uintptr_t>(stream), &decode, &error),
              error, "cugeo_raster_decode_nvtiff_window");
  cugeo_raster_ok(cugeo_raster_nvtiff_decode_wait(decode, &error), error,
              "cugeo_raster_nvtiff_decode_wait(ROI)");
  std::vector<uint16_t> roi_decoded(roi_reference.size());
  cuda_ok(cudaMemcpy(roi_decoded.data(), device_roi,
                     roi_decoded.size() * sizeof(uint16_t),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(nvTIFF ROI)");
  if (roi_decoded != roi_reference)
    fail("direct nvTIFF ROI decode", "pixels differ from GDAL reference");
  cugeo_raster_nvtiff_decode_release(decode);
  cuda_ok(cudaFree(device_roi), "cudaFree(nvTIFF ROI)");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 4 && argc != 5) {
    std::fprintf(stderr,
                 "usage: %s FIXTURE.tif NVIMAGECODEC_EXTENSIONS OUTPUT.tif "
                 "[--skip-nvimagecodec]\n",
                 argv[0]);
    return 2;
  }
  const bool skip_nvimagecodec =
      argc == 5 && std::strcmp(argv[4], "--skip-nvimagecodec") == 0;
  if (argc == 5 && !skip_nvimagecodec) return 2;
  int device_count = 0;
  const cudaError_t count_status = cudaGetDeviceCount(&device_count);
  if (count_status != cudaSuccess || device_count == 0) {
    std::fprintf(stderr, "SKIP: no visible CUDA device: %s\n",
                 cudaGetErrorString(count_status));
    return 77;
  }
  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");
  CUcontext context = nullptr;
  driver_ok(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  if (context == nullptr) fail("cuCtxGetCurrent", "no current CUDA context");
  const uintptr_t context_value = reinterpret_cast<uintptr_t>(context);

  stage("owned CUDA sampler");
  check_owned_sampler(stream, context_value);
  stage("cugeo-proj CUDA reprojection");
  check_cuda_reproject(stream, context_value);
  stage("direct nvTIFF full/ROI decode");
  check_nvtiff(argv[1], stream);
  if (!skip_nvimagecodec) {
    stage("nvImageCodec TIFF suite");
    check_nvimagecodec(argv[1], argv[2], argv[3], stream);
  }
  cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  std::puts("cugeo-raster GPU smoke passed");
  return 0;
}
