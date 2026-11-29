// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/cuda_driver.hpp>
#include <cugeo/proj/proj.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void check(cudaError_t value, const char* operation) {
  if (value != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(value));
  }
}

struct device_storage final {
  explicit device_storage(std::size_t count) : count(count) {
    check(cudaMalloc(&x, count * sizeof(double)), "cudaMalloc(x)");
    check(cudaMalloc(&y, count * sizeof(double)), "cudaMalloc(y)");
    check(cudaMalloc(&out_x, count * sizeof(double)), "cudaMalloc(out_x)");
    check(cudaMalloc(&out_y, count * sizeof(double)), "cudaMalloc(out_y)");
    check(cudaMalloc(&status, count), "cudaMalloc(status)");
  }
  ~device_storage() {
    cudaFree(status);
    cudaFree(out_y);
    cudaFree(out_x);
    cudaFree(y);
    cudaFree(x);
  }
  std::size_t count;
  double* x = nullptr;
  double* y = nullptr;
  double* out_x = nullptr;
  double* out_y = nullptr;
  std::uint8_t* status = nullptr;
};

}  // namespace

int main() {
  const auto selected_device = cudaSetDevice(0);
  if (selected_device == cudaErrorNoDevice ||
      selected_device == cudaErrorInsufficientDriver) {
    return 77;
  }
  check(selected_device, "cudaSetDevice");
  check(cudaFree(nullptr), "CUDA context initialization");
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
    throw std::runtime_error("CUDA did not provide a current context");
  }
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags");

  {
    constexpr std::size_t count = 2;
    const std::array<double, count> longitude{3.0, 3.0};
    const std::array<double, count> latitude{0.0, 1.0};
    auto storage = std::make_shared<device_storage>(count);
    check(cudaMemcpyAsync(storage->x, longitude.data(), sizeof(longitude),
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync(x)");
    check(cudaMemcpyAsync(storage->y, latitude.data(), sizeof(latitude),
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync(y)");

    auto plan = cugeo::proj::plan::from_epsg(4326, 32631);
    auto prepared = plan.prepare(cugeo::proj::context_ref(context));
    auto workspace = prepared.make_workspace(count);
    const cugeo::proj::device_transform_io io{
        cugeo::proj::device_input_buffer(storage->x, count * sizeof(double), 0,
                                     sizeof(double), count),
        cugeo::proj::device_input_buffer(storage->y, count * sizeof(double), 0,
                                     sizeof(double), count),
        cugeo::proj::device_output_buffer(storage->out_x, count * sizeof(double), 0,
                                      sizeof(double), count),
        cugeo::proj::device_output_buffer(storage->out_y, count * sizeof(double), 0,
                                      sizeof(double), count),
        {}, {},
        cugeo::proj::status_buffer(
            reinterpret_cast<cugeo::proj::row_status*>(storage->status), count, 0, 1,
            count),
        {}};
    cugeo::proj::resource_lease lease;
    lease.retain(storage);
    auto execution = prepared.enqueue(
        workspace, io, cugeo::proj::stream_ref(reinterpret_cast<CUstream>(stream)),
        std::move(lease));
    execution.wait();

    std::array<cugeo::proj::row_status, count> status{};
    check(cudaMemcpy(status.data(), storage->status, count, cudaMemcpyDeviceToHost),
          "cudaMemcpy(status)");
    for (const auto row : status) {
      if (row != cugeo::proj::row_status::ok) return 1;
    }
  }

  check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  check(cudaDeviceReset(), "cudaDeviceReset");
  std::cout << "CUDA C++ wrapper example completed\n";
  return 0;
}
