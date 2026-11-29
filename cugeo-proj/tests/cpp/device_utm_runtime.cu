// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/experimental/device/transform.cuh>
#include "../support/cuda_harness.cuh"

#include <cuda_runtime_api.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace device = cugeo::proj::experimental::device_v1;

using cugeo_proj_test::check_cuda;

template <device::direction Direction>
__global__ void transform_kernel(
    device::utm_plan<Direction> plan, const device::coordinate2d* input,
    const std::uint8_t* validity, device::result2d* output, std::size_t count) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < count) {
    output[row] = device::transform(plan, input[row], validity[row] != 0);
  }
}

template <device::direction Direction, std::size_t Count>
std::array<device::result2d, Count> run(
    const device::utm_plan<Direction>& plan,
    const std::array<device::coordinate2d, Count>& input,
    const std::array<std::uint8_t, Count>& validity) {
  device::coordinate2d* device_input = nullptr;
  std::uint8_t* device_validity = nullptr;
  device::result2d* device_output = nullptr;
  check_cuda(cudaMalloc(&device_input, sizeof(input)), "cudaMalloc(input)");
  check_cuda(cudaMalloc(&device_validity, sizeof(validity)), "cudaMalloc(validity)");
  check_cuda(cudaMalloc(&device_output, sizeof(device::result2d) * Count),
             "cudaMalloc(output)");
  check_cuda(cudaMemcpy(device_input, input.data(), sizeof(input), cudaMemcpyHostToDevice),
             "cudaMemcpy(input)");
  check_cuda(cudaMemcpy(device_validity, validity.data(), sizeof(validity),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy(validity)");
  transform_kernel<<<1, 32>>>(plan, device_input, device_validity, device_output,
                              Count);
  check_cuda(cudaGetLastError(), "transform kernel launch");
  std::array<device::result2d, Count> result{};
  check_cuda(cudaMemcpy(result.data(), device_output, sizeof(result),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy(output)");
  check_cuda(cudaFree(device_output), "cudaFree(output)");
  check_cuda(cudaFree(device_validity), "cudaFree(validity)");
  check_cuda(cudaFree(device_input), "cudaFree(input)");
  return result;
}

void check_all_zones_against_host_oracle() {
  for (std::uint32_t zone = 1; zone <= 60; ++zone) {
    for (const bool south : std::array{false, true}) {
      const auto projected_epsg = (south ? 32700u : 32600u) + zone;
      const double central = -183.0 + 6.0 * static_cast<double>(zone);
      const double latitude = south ? -1.0 : 1.0;
      const std::array<device::coordinate2d, 8> input{{
          {central, latitude},
          {central - 3.0, latitude},
          {central + 3.0, latitude},
          {std::nextafter(central + 3.0, INFINITY), latitude},
          {NAN, latitude},
          {INFINITY, latitude},
          {std::numeric_limits<double>::max(), latitude},
          {central, latitude},
      }};
      const std::array<std::uint8_t, 8> validity{1, 1, 1, 1, 1, 1, 1, 0};
      std::array<double, 8> host_x{};
      std::array<double, 8> host_y{};
      std::array<double, 8> input_x{};
      std::array<double, 8> input_y{};
      for (std::size_t row = 0; row < input.size(); ++row) {
        input_x[row] = input[row].x;
        input_y[row] = input[row].y;
      }
      std::array<cugeo::proj::row_status, 8> host_status{};
      std::array<std::uint8_t, 1> input_bits{0x7f};
      std::array<std::uint8_t, 1> output_bits{};
      const auto forward_host = cugeo::proj::plan::from_epsg(4326, projected_epsg);
      forward_host.transform({
          cugeo::proj::host_input_buffer(input_x),
          cugeo::proj::host_input_buffer(input_y),
          cugeo::proj::host_output_buffer(host_x),
          cugeo::proj::host_output_buffer(host_y),
          cugeo::proj::input_validity(input_bits.data(), input_bits.size(), 0,
                                  input.size()),
          cugeo::proj::output_validity(output_bits.data(), output_bits.size(), 0,
                                   input.size()),
          cugeo::proj::status_buffer(host_status),
      });
      const auto forward =
          device::utm_plan<device::direction::forward>::from(forward_host.ref());
      const auto actual = run(forward, input, validity);
      for (std::size_t row = 0; row < input.size(); ++row) {
        assert(static_cast<std::uint8_t>(actual[row].status) ==
               static_cast<std::uint8_t>(host_status[row]));
        const auto expected_valid = static_cast<std::uint8_t>(
            (output_bits[0] & (1u << row)) != 0);
        assert(actual[row].output_valid == expected_valid);
        if (host_status[row] == cugeo::proj::row_status::ok) {
          assert(std::abs(actual[row].coordinate.x - host_x[row]) <= 1.0e-6);
          assert(std::abs(actual[row].coordinate.y - host_y[row]) <= 1.0e-6);
        } else {
          assert(std::isnan(actual[row].coordinate.x));
          assert(std::isnan(actual[row].coordinate.y));
        }
      }

      const auto inverse_host = cugeo::proj::plan::from_epsg(projected_epsg, 4326);
      const auto inverse =
          device::utm_plan<device::direction::inverse>::from(inverse_host.ref());
      const std::array<device::coordinate2d, 3> inverse_input{{
          actual[0].coordinate, actual[1].coordinate, actual[2].coordinate}};
      const auto inverse_actual =
          run(inverse, inverse_input, std::array<std::uint8_t, 3>{1, 1, 1});
      std::array<double, 3> projected_x{host_x[0], host_x[1], host_x[2]};
      std::array<double, 3> projected_y{host_y[0], host_y[1], host_y[2]};
      std::array<double, 3> expected_lon{};
      std::array<double, 3> expected_lat{};
      std::array<cugeo::proj::row_status, 3> inverse_status{};
      inverse_host.transform({
          cugeo::proj::host_input_buffer(projected_x),
          cugeo::proj::host_input_buffer(projected_y),
          cugeo::proj::host_output_buffer(expected_lon),
          cugeo::proj::host_output_buffer(expected_lat),
          {}, {}, cugeo::proj::status_buffer(inverse_status),
      });
      for (std::size_t row = 0; row < inverse_input.size(); ++row) {
        assert(static_cast<std::uint8_t>(inverse_actual[row].status) ==
               static_cast<std::uint8_t>(inverse_status[row]));
        if (inverse_status[row] == cugeo::proj::row_status::ok) {
          assert(std::abs(inverse_actual[row].coordinate.x - expected_lon[row]) <=
                 1.0e-11);
          assert(std::abs(inverse_actual[row].coordinate.y - expected_lat[row]) <=
                 1.0e-11);
        }
      }
    }
  }
}

int main() {
  const auto device_result = cudaSetDevice(0);
  if (device_result == cudaErrorNoDevice ||
      device_result == cudaErrorInsufficientDriver) {
    return 77;
  }
  check_cuda(device_result, "cudaSetDevice");
  check_all_zones_against_host_oracle();

  const auto forward_host = cugeo::proj::plan::from_epsg(4326, 32631);
  const auto forward =
      device::utm_plan<device::direction::forward>::from(forward_host.ref());
  const std::array<device::coordinate2d, 5> geographic{{
      {3.0, 0.0},
      {3.0, 1.0},
      {3.0, 91.0},
      {NAN, 0.0},
      {3.0, 0.0},
  }};
  const std::array<std::uint8_t, 5> validity{1, 1, 1, 1, 0};
  const auto projected = run(forward, geographic, validity);
  assert(projected[0].status == device::row_status::ok);
  assert(std::abs(projected[0].coordinate.x - 500000.0) < 1.0e-6);
  assert(std::abs(projected[0].coordinate.y) < 1.0e-6);
  assert(projected[0].output_valid == 1);
  assert(projected[2].status == device::row_status::out_of_domain);
  assert(std::isnan(projected[2].coordinate.x));
  assert(projected[2].output_valid == 1);
  assert(projected[3].status == device::row_status::invalid_input);
  assert(projected[4].status == device::row_status::null_input);
  assert(projected[4].output_valid == 0);

  const auto inverse_host = cugeo::proj::plan::from_epsg(32631, 4326);
  const auto inverse =
      device::utm_plan<device::direction::inverse>::from(inverse_host.ref());
  const std::array<device::coordinate2d, 2> projected_input{{
      projected[0].coordinate,
      projected[1].coordinate,
  }};
  const auto geographic_result =
      run(inverse, projected_input, std::array<std::uint8_t, 2>{1, 1});
  assert(geographic_result[0].status == device::row_status::ok);
  assert(std::abs(geographic_result[0].coordinate.x - 3.0) < 1.0e-11);
  assert(std::abs(geographic_result[0].coordinate.y) < 1.0e-11);
  assert(geographic_result[1].status == device::row_status::ok);
  assert(std::abs(geographic_result[1].coordinate.x - 3.0) < 1.0e-11);
  assert(std::abs(geographic_result[1].coordinate.y - 1.0) < 1.0e-11);

  return 0;
}
