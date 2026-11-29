// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/cuda_driver.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

CUcontext expected_context = nullptr;
unsigned retain_count = 0;
unsigned release_count = 0;
unsigned context_mismatches = 0;

void check_context() {
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected_context)
    ++context_mismatches;
}

void owner_retain(void *) {
  check_context();
  ++retain_count;
}

void owner_release(void *) {
  check_context();
  ++release_count;
}

cugeo_raster_cuda_owner_v1 owner(void *value) {
  cugeo_raster_cuda_owner_v1 result{};
  result.abi_size = sizeof(result);
  result.owner = value;
  result.retain = owner_retain;
  result.release = owner_release;
  return result;
}

}  // namespace

int main() {
  if (cudaSetDevice(0) != cudaSuccess ||
      cuCtxGetCurrent(&expected_context) != CUDA_SUCCESS ||
      expected_context == nullptr)
    return 2;

  constexpr size_t width = 2;
  constexpr size_t height = 2;
  constexpr size_t bands = 3;
  constexpr size_t bytes = width * height * bands;
  const uint8_t input[bytes] = {1, 11, 21, 2, 12, 22,
                                3, 13, 23, 4, 14, 24};
  const uint8_t expected[bytes] = {1, 2, 3, 4, 11, 12,
                                   13, 14, 21, 22, 23, 24};
  void *source = nullptr;
  void *destination = nullptr;
  cudaStream_t stream = nullptr;
  if (cudaMalloc(&source, bytes) != cudaSuccess ||
      cudaMalloc(&destination, bytes) != cudaSuccess ||
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
    return 3;

  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_layout_cuda_options_v1 options{};
  options.abi_size = sizeof(options);
  options.cuda_context = reinterpret_cast<uintptr_t>(expected_context);
  options.width = width;
  options.height = height;
  options.source_bands = bands;
  options.dtype = CUGEO_RASTER_UINT8;

  if (cuCtxSetCurrent(nullptr) != CUDA_SUCCESS) return 4;
  cugeo::raster::cuda::layout_copy_prepared prepared;
  try {
    prepared = cugeo::raster::cuda::layout_copy_prepared::create(options);
  } catch (const cugeo::raster::error &caught) {
    std::fprintf(stderr, "prepare failed (%u): %s\n",
                 static_cast<unsigned>(caught.code()), caught.what());
    return 5;
  }
  CUcontext after = reinterpret_cast<CUcontext>(1);
  if (cuCtxGetCurrent(&after) != CUDA_SUCCESS || after != nullptr) return 6;

  cugeo_raster_layout_cuda_io_v1 io{};
  io.abi_size = sizeof(io);
  io.source = {sizeof(cugeo_raster_raster_v1), CUGEO_RASTER_UINT8, source, bytes,
               width, height, bands, width * bands, bands, 1};
  io.destination = {sizeof(cugeo_raster_raster_v1), CUGEO_RASTER_UINT8, destination,
                    bytes, width, height, bands, width, 1, width * height};
  io.source_owner = owner(source);
  io.destination_owner = owner(destination);

  auto invalid_io = io;
  invalid_io.flags = 1;
  auto *rejected = reinterpret_cast<cugeo_raster_layout_cuda_execution *>(1);
  if (cugeo_raster_layout_cuda_enqueue_v1(
          prepared.native_handle(), &invalid_io,
          reinterpret_cast<uintptr_t>(stream), &rejected, &error) !=
          CUGEO_RASTER_INVALID_ARGUMENT ||
      rejected != nullptr || retain_count != 0 || release_count != 0 ||
      context_mismatches != 0)
    return 7;
  if (cuCtxGetCurrent(&after) != CUDA_SUCCESS || after != nullptr) return 10;

  for (cudaStream_t selected :
       {cudaStream_t{nullptr}, cudaStreamLegacy, cudaStreamPerThread, stream}) {
    if (cuCtxSetCurrent(expected_context) != CUDA_SUCCESS ||
        cudaMemcpyAsync(source, input, bytes, cudaMemcpyHostToDevice, selected) !=
            cudaSuccess ||
        cudaMemsetAsync(destination, 0xcd, bytes, selected) != cudaSuccess ||
        cuCtxSetCurrent(nullptr) != CUDA_SUCCESS)
      return 3;
    retain_count = release_count = 0;
    cugeo::raster::cuda::layout_copy_execution execution;
    try {
      execution = prepared.enqueue(io, cugeo::raster::stream_ref(selected));
    } catch (const cugeo::raster::error &caught) {
      std::fprintf(stderr, "enqueue failed (%u): %s\n",
                   static_cast<unsigned>(caught.code()), caught.what());
      return 8;
    }
    if (retain_count != 2 || context_mismatches != 0) return 9;
    if (cuCtxGetCurrent(&after) != CUDA_SUCCESS || after != nullptr) return 10;
    try {
      (void)execution.query();
      execution.wait();
      const cugeo_raster_layout_cuda_receipt_v1 receipt = execution.receipt();
      if (receipt.device_complete == 0 ||
          receipt.layout_conversion_bytes != bytes)
        return 11;
      execution.close();
    } catch (const cugeo::raster::error &caught) {
      std::fprintf(stderr, "execution completion failed (%u): %s\n",
                   static_cast<unsigned>(caught.code()), caught.what());
      return 11;
    }
    if (execution.native_handle() != nullptr || release_count != 2 ||
        context_mismatches != 0)
      return 12;
    if (cuCtxGetCurrent(&after) != CUDA_SUCCESS || after != nullptr) return 13;
    if (cuCtxSetCurrent(expected_context) != CUDA_SUCCESS) return 15;
    uint8_t output[bytes]{};
    if (cudaMemcpy(output, destination, bytes, cudaMemcpyDeviceToHost) !=
            cudaSuccess ||
        std::memcmp(output, expected, bytes) != 0)
      return 16;
    if (cuCtxSetCurrent(nullptr) != CUDA_SUCCESS) return 15;
  }
  try {
    prepared.close();
  } catch (const cugeo::raster::error &caught) {
    std::fprintf(stderr, "prepared close failed (%u): %s\n",
                 static_cast<unsigned>(caught.code()), caught.what());
    return 14;
  }
  if (prepared.native_handle() != nullptr ||
      cuCtxGetCurrent(&after) != CUDA_SUCCESS || after != nullptr)
    return 14;

  if (cuCtxSetCurrent(expected_context) != CUDA_SUCCESS) return 15;
  if (cudaStreamDestroy(stream) != cudaSuccess || cudaFree(source) != cudaSuccess ||
      cudaFree(destination) != cudaSuccess)
    return 17;
  std::puts("cugeo-raster CUDA layout C++ RAII smoke passed");
  return 0;
}
