// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void checked(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

extern "C" __global__ void cugeo_geometry_cudf_calibration_default_stream_kernel(std::uint32_t* value) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *value = 0xD00D1234U;
}

extern "C" __global__ void cugeo_geometry_cudf_calibration_explicit_nonblocking_stream_kernel(
  std::uint32_t* value) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *value = 0xE11E5678U;
}

}  // namespace

int main() {
  cudaStream_t explicit_stream{};
  std::uint32_t* default_device{};
  std::uint32_t* explicit_device{};
  std::uint32_t* default_host{};
  std::uint32_t* explicit_host{};
  try {
    checked(cudaSetDevice(0));
    checked(cudaStreamCreateWithFlags(&explicit_stream, cudaStreamNonBlocking));
    unsigned int flags{};
    checked(cudaStreamGetFlags(explicit_stream, &flags));
    if (explicit_stream == nullptr || flags != cudaStreamNonBlocking)
      throw std::runtime_error("calibration stream is not explicit nonblocking");
    checked(cudaMalloc(reinterpret_cast<void**>(&default_device), sizeof(*default_device)));
    checked(cudaMalloc(reinterpret_cast<void**>(&explicit_device), sizeof(*explicit_device)));
    checked(cudaMallocHost(reinterpret_cast<void**>(&default_host), sizeof(*default_host)));
    checked(cudaMallocHost(reinterpret_cast<void**>(&explicit_host), sizeof(*explicit_host)));

    checked(cudaMemsetAsync(default_device, 0xA5, sizeof(*default_device), nullptr));
    cugeo_geometry_cudf_calibration_default_stream_kernel<<<1, 1, 0, nullptr>>>(default_device);
    checked(cudaGetLastError());
    checked(cudaMemcpyAsync(default_host, default_device, sizeof(*default_host),
                            cudaMemcpyDeviceToHost, nullptr));

    checked(cudaMemsetAsync(explicit_device, 0x5A, sizeof(*explicit_device), explicit_stream));
    cugeo_geometry_cudf_calibration_explicit_nonblocking_stream_kernel<<<1, 1, 0, explicit_stream>>>(
      explicit_device);
    checked(cudaGetLastError());
    checked(cudaMemcpyAsync(explicit_host, explicit_device, sizeof(*explicit_host),
                            cudaMemcpyDeviceToHost, explicit_stream));

    checked(cudaStreamSynchronize(nullptr));
    checked(cudaStreamSynchronize(explicit_stream));
    if (*default_host != 0xD00D1234U || *explicit_host != 0xE11E5678U)
      throw std::runtime_error("calibration result mismatch");

    std::cout << "{\"passed\":true,\"qualification\":false,"
                 "\"default_kernel\":\"cugeo_geometry_cudf_calibration_default_stream_kernel\","
                 "\"explicit_kernel\":\"cugeo_geometry_cudf_calibration_explicit_nonblocking_stream_kernel\","
                 "\"explicit_stream_nonblocking\":true,\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"};
    bool first = true;
    for (std::string line; std::getline(maps, line);) {
      if (!first) std::cout << ',';
      first = false;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";

    checked(cudaFreeHost(explicit_host));
    explicit_host = nullptr;
    checked(cudaFreeHost(default_host));
    default_host = nullptr;
    checked(cudaFree(explicit_device));
    explicit_device = nullptr;
    checked(cudaFree(default_device));
    default_device = nullptr;
    checked(cudaStreamDestroy(explicit_stream));
    explicit_stream = nullptr;
    return 0;
  } catch (std::exception const& error) {
    if (explicit_host) cudaFreeHost(explicit_host);
    if (default_host) cudaFreeHost(default_host);
    if (explicit_device) cudaFree(explicit_device);
    if (default_device) cudaFree(default_device);
    if (explicit_stream) cudaStreamDestroy(explicit_stream);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
