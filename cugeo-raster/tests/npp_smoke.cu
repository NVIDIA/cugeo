// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/raster/raster.h"
#include "kernels/cuda/npp.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

[[noreturn]] void fail(const char *operation, const char *detail) {
  std::fprintf(stderr, "%s failed: %s\n", operation, detail);
  std::exit(1);
}

void cuda_ok(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

void check_npp(cudaStream_t stream) {
  constexpr size_t width = 2;
  constexpr size_t height = 2;
  constexpr size_t bands = 3;
  const std::vector<uint16_t> source = {1, 2, 3, 4, 5, 6,
                                        7, 8, 9, 10, 11, 12};
  std::vector<uint16_t> result(source.size(), 0);
  uint16_t *device_source = nullptr;
  uint16_t *device_destination = nullptr;
  cuda_ok(cudaMalloc(&device_source, source.size() * sizeof(uint16_t)),
          "cudaMalloc(NPP source)");
  cuda_ok(cudaMalloc(&device_destination, result.size() * sizeof(uint16_t)),
          "cudaMalloc(NPP destination)");
  cuda_ok(cudaMemcpyAsync(device_source, source.data(),
                          source.size() * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync(NPP source)");
  const double identity[6] = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  const int status = cugeo_raster_npp_affine_u16(
      device_source, width, height, width * bands * sizeof(uint16_t),
      device_destination, width, height, width * bands * sizeof(uint16_t),
      bands, identity, CUGEO_RASTER_NEAREST,
      reinterpret_cast<uintptr_t>(stream));
  if (status != 0) {
    char detail[64];
    std::snprintf(detail, sizeof(detail), "NppStatus %d", status);
    fail("cugeo_raster_npp_affine_u16", detail);
  }
  cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(NPP)");
  cuda_ok(cudaMemcpy(result.data(), device_destination,
                     result.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          "cudaMemcpy(NPP destination)");
  if (result != source) fail("NPP affine", "identity pixels differ");
  cuda_ok(cudaFree(device_destination), "cudaFree(NPP destination)");
  cuda_ok(cudaFree(device_source), "cudaFree(NPP source)");
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::fprintf(stderr, "no CUDA device\n");
    return 77;
  }
  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");
  check_npp(stream);
  cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  std::puts("NPP identity affine matched");
  return 0;
}
