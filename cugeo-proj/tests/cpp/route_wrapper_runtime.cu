// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/cuda_driver.hpp>
#include <cugeo/proj/proj.hpp>
#include "../support/cuda_harness.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

using cugeo_proj_test::check_cuda;
using cugeo_proj_test::complete_device_writes;

[[noreturn]] void fail(const std::string& message) {
  std::fprintf(stderr, "C++ route runtime failure: %s\n", message.c_str());
  std::exit(1);
}

constexpr std::size_t count = 5;
constexpr std::size_t bytes = count * sizeof(double);

cugeo::proj::device_input_buffer input(const double* values) {
  return cugeo::proj::device_input_buffer(values, bytes, 0, sizeof(double), count);
}

cugeo::proj::device_output_buffer output(double* values) {
  return cugeo::proj::device_output_buffer(values, bytes, 0, sizeof(double), count);
}

}  // namespace

int main() {
  const cugeo_proj_test::FailureScope scope("C++ route runtime failure:");
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("CUDA device unavailable: C++ route runtime UNTESTED");
    return 77;
  }
  check_cuda(cudaFree(nullptr), "CUDA context initialization");
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
    fail("CUDA did not provide a current context");
  }
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags");

  const std::array<double, count> longitude{0.0, 10.0, -120.5, 0.0, 3.0};
  const std::array<double, count> latitude{0.0, 45.0, -33.25, 0.0, 50.0};
  const std::array<double, count> height{0.0, 100.0, -20.0, 0.0, NAN};
  const std::array<std::uint8_t, 1> valid{0b00010111};

  auto plan = cugeo::proj::plan::from_crs("EPSG:4979", "EPSG:4978");
  std::array<double, count> host_x{};
  std::array<double, count> host_y{};
  std::array<double, count> host_z{};
  std::array<cugeo::proj::row_status, count> host_status{};
  std::array<cugeo::proj::row_failure, count> host_failures{};
  plan.transform(cugeo::proj::host_transform_io_3d{
      cugeo::proj::host_input_buffer(longitude), cugeo::proj::host_input_buffer(latitude),
      cugeo::proj::host_input_buffer(height), cugeo::proj::host_output_buffer(host_x),
      cugeo::proj::host_output_buffer(host_y), cugeo::proj::host_output_buffer(host_z),
      cugeo::proj::input_validity(valid.data(), valid.size(), 0, count), {},
      cugeo::proj::status_buffer(host_status), cugeo::proj::failure_buffer(host_failures)});

  double* device_values = nullptr;
  std::uint8_t* device_rows = nullptr;
  check_cuda(cudaMalloc(&device_values, 6 * bytes), "cudaMalloc(values)");
  check_cuda(cudaMalloc(&device_rows, 3 * count), "cudaMalloc(rows)");
  check_cuda(cudaMemcpy(device_values, longitude.data(), bytes, cudaMemcpyHostToDevice), "copy x");
  check_cuda(cudaMemcpy(device_values + count, latitude.data(), bytes, cudaMemcpyHostToDevice),
             "copy y");
  check_cuda(cudaMemcpy(device_values + 2 * count, height.data(), bytes, cudaMemcpyHostToDevice),
             "copy z");
  check_cuda(cudaMemcpy(device_rows + 2 * count, valid.data(), 1, cudaMemcpyHostToDevice),
             "copy validity");
  complete_device_writes("complete input copies");

  {
    auto prepared = plan.prepare(cugeo::proj::context_ref(context));
    if (prepared.explain().empty()) fail("prepared explain is empty");
    auto workspace = prepared.make_workspace(count);
    const cugeo::proj::device_transform_io_3d io{
        input(device_values), input(device_values + count), input(device_values + 2 * count),
        output(device_values + 3 * count), output(device_values + 4 * count),
        output(device_values + 5 * count),
        cugeo::proj::input_validity(device_rows + 2 * count, 1, 0, count), {},
        cugeo::proj::status_buffer(reinterpret_cast<cugeo::proj::row_status*>(device_rows), count, 0, 1,
                               count),
        cugeo::proj::failure_buffer(reinterpret_cast<cugeo::proj::row_failure*>(device_rows + count),
                                count, 0, 1, count)};
    auto execution = prepared.enqueue(
        workspace, io, cugeo::proj::stream_ref(reinterpret_cast<CUstream>(stream)), {});
    execution.wait();

    bool rejected = false;
    try {
      static_cast<void>(prepared.enqueue(
          workspace,
          cugeo::proj::device_transform_io{input(device_values), input(device_values + count),
                                       output(device_values + 3 * count),
                                       output(device_values + 4 * count), {}, {}, {}, {}},
          cugeo::proj::stream_ref(reinterpret_cast<CUstream>(stream)), {}));
    } catch (const cugeo::proj::error& value) {
      rejected = value.code() == cugeo::proj::error_code::invalid_argument;
    }
    if (!rejected) fail("a two-dimensional descriptor was accepted by a 3D plan");
  }

  std::array<double, 3 * count> device_out{};
  std::array<std::uint8_t, 2 * count> device_meta{};
  check_cuda(cudaMemcpy(device_out.data(), device_values + 3 * count, 3 * bytes,
                        cudaMemcpyDeviceToHost),
             "copy outputs");
  check_cuda(cudaMemcpy(device_meta.data(), device_rows, 2 * count, cudaMemcpyDeviceToHost),
             "copy rows");

  double maximum = 0.0;
  for (std::size_t row = 0; row < count; ++row) {
    if (device_meta[row] != static_cast<std::uint8_t>(host_status[row])) {
      fail("status differs at row " + std::to_string(row));
    }
    if (device_meta[count + row] != static_cast<std::uint8_t>(host_failures[row])) {
      fail("failure cause differs at row " + std::to_string(row));
    }
    const std::array<double, 3> host{host_x[row], host_y[row], host_z[row]};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double device = device_out[axis * count + row];
      if (host_status[row] != cugeo::proj::row_status::ok) {
        if (!std::isnan(device)) fail("failed row is not NaN at row " + std::to_string(row));
        continue;
      }
      maximum = std::fmax(maximum, std::fabs(device - host[axis]));
    }
  }
  if (host_status[3] != cugeo::proj::row_status::null_input ||
      host_failures[4] != cugeo::proj::row_failure::invalid_input) {
    fail("the expected null and invalid rows were not reported");
  }
  if (!(maximum <= 1.0e-6)) fail("coordinate difference exceeds one micrometre");

  {
    const auto native_utm = cugeo::proj::plan::from_crs(
        "EPSG:4326", "EPSG:32631", {}, cugeo::proj::axis_order::native);
    if (native_utm.dimensions() != 2 || native_utm.native_handle() != nullptr) {
      fail("native-axis UTM did not select a 2D route");
    }
    auto prepared = native_utm.prepare(cugeo::proj::context_ref(context));
    if (prepared.native_route_handle() == nullptr) fail("UTM prepared no route");
    auto workspace = prepared.make_workspace(count);
    const std::array<double, count> latitudes{0.0, 0.0, NAN, 0.0, NAN};
    const std::array<double, count> longitudes{3.0, 3.0, 3.0, 3.0, 3.0};
    const std::array expected_status{
        cugeo::proj::row_status::ok, cugeo::proj::row_status::ok,
        cugeo::proj::row_status::invalid_input, cugeo::proj::row_status::null_input,
        cugeo::proj::row_status::invalid_input};
    const std::array expected_causes{
        cugeo::proj::row_failure::none, cugeo::proj::row_failure::none,
        cugeo::proj::row_failure::invalid_input, cugeo::proj::row_failure::none,
        cugeo::proj::row_failure::invalid_input};
    std::uint8_t* device_valid = nullptr;
    check_cuda(cudaMalloc(&device_valid, 4), "cudaMalloc(2D output validity)");
    check_cuda(cudaMemcpyAsync(device_values, latitudes.data(), bytes, cudaMemcpyHostToDevice,
                               stream), "copy 2D latitude");
    check_cuda(cudaMemcpyAsync(device_values + count, longitudes.data(), bytes,
                               cudaMemcpyHostToDevice, stream), "copy 2D longitude");
    check_cuda(cudaMemcpyAsync(device_rows + 2 * count, valid.data(), 1,
                               cudaMemcpyHostToDevice, stream), "copy 2D validity");
    for (const bool with_causes : {false, true}) {
      check_cuda(cudaMemsetAsync(device_rows, 0xff, count, stream), "prefill 2D status");
      check_cuda(cudaMemsetAsync(device_rows + count,
                                 static_cast<int>(cugeo::proj::row_failure::grid_nodata),
                                 count, stream), "prefill 2D causes");
      check_cuda(cudaMemsetAsync(device_valid, 0xff, 4, stream), "prefill 2D validity");
      check_cuda(cudaMemsetAsync(device_values + 3 * count, 0, 2 * bytes, stream),
                 "prefill 2D coordinates");
      cugeo::proj::device_transform_io io{
          input(device_values), input(device_values + count),
          output(device_values + 3 * count), output(device_values + 4 * count),
          cugeo::proj::input_validity(device_rows + 2 * count, 1, 0, count),
          cugeo::proj::output_validity(device_valid, 4, 0, count),
          cugeo::proj::status_buffer(
              reinterpret_cast<cugeo::proj::row_status*>(device_rows), count, 0, 1, count),
          {}};
      if (with_causes) {
        io.failure_causes = cugeo::proj::failure_buffer(
            reinterpret_cast<cugeo::proj::row_failure*>(device_rows + count),
            count, 0, 1, count);
      }
      auto execution = prepared.enqueue(
          workspace, io, cugeo::proj::stream_ref(reinterpret_cast<CUstream>(stream)), {});
      execution.wait();
      std::array<std::uint8_t, 4> out_valid{};
      check_cuda(cudaMemcpy(device_out.data(), device_values + 3 * count, 2 * bytes,
                            cudaMemcpyDeviceToHost), "copy 2D outputs");
      check_cuda(cudaMemcpy(device_meta.data(), device_rows, 2 * count,
                            cudaMemcpyDeviceToHost), "copy 2D rows");
      check_cuda(cudaMemcpy(out_valid.data(), device_valid, 4, cudaMemcpyDeviceToHost),
                 "copy 2D output validity");
      if ((out_valid[0] & 0b00011111) != 0b00010111) fail("2D output validity differs");
      for (std::size_t row = 0; row < count; ++row) {
        if (device_meta[row] != static_cast<std::uint8_t>(expected_status[row])) {
          fail("2D status differs at row " + std::to_string(row));
        }
        if (expected_status[row] == cugeo::proj::row_status::ok) {
          if (!(std::hypot(device_out[row] - 500000.0, device_out[count + row]) <= 1.0e-6)) {
            fail("2D coordinate error exceeds one micrometre");
          }
        } else if (!std::isnan(device_out[row]) || !std::isnan(device_out[count + row])) {
          fail("2D failed row is not NaN at row " + std::to_string(row));
        }
        const auto expected = with_causes ? expected_causes[row]
                                          : cugeo::proj::row_failure::grid_nodata;
        if (device_meta[count + row] != static_cast<std::uint8_t>(expected)) {
          fail("2D failure cause differs at row " + std::to_string(row));
        }
      }
    }
    check_cuda(cudaFree(device_valid), "cudaFree(2D output validity)");
  }

  check_cuda(cudaFree(device_values), "cudaFree(values)");
  check_cuda(cudaFree(device_rows), "cudaFree(rows)");
  check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
  std::printf("C++ route runtime: maximum coordinate difference from PROJ %.3g m\n", maximum);
  std::puts("C++ route runtime: PASS");
  return 0;
}
