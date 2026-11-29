// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device execution of resolved routes against the PROJ host path, and caller
// kernels against batch execution.

#include "cugeo/proj/resolution.h"
#include <cugeo/proj/experimental/device/route.cuh>
#include "cuda_api_error_probes.h"
#include "support/cuda_harness.cuh"
#include "support/vertical_grid.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using cugeo_proj_test::buffer;
using cugeo_proj_test::check;
using cugeo_proj_test::check_cuda;
using cugeo_proj_test::expect;
using cugeo_proj_test::fail;
using cugeo_proj_test::Grid;
using cugeo_proj_test::remove_directory;
using cugeo_proj_test::temporary_directory;
using cugeo_proj_test::write_grid;

cugeo_proj_error new_error() {
  cugeo_proj_error error{};
  error.abi_size = sizeof(error);
  return error;
}

constexpr float kNodata = -32768.0f;

const Grid kRegional{-2.0, 2.0, 1.0, 5, 5};
const Grid kGlobal{-180.0, 90.0, 30.0, 13, 7};
const Grid kFlorida{-82.0, 28.0, 0.25, 13, 13};
const Grid kCanada{-150.0, 90.0, 2.5, 48, 24};

float regional_value(double longitude, double latitude) {
  if (longitude == 1.0 && latitude == -1.0) return kNodata;
  if (longitude == 2.0 && latitude <= -1.0) return kNodata;
  return float(10.0 + 0.5 * longitude + 0.25 * latitude +
               0.01 * longitude * latitude);
}

float florida_value(double longitude, double latitude) {
  if ((longitude == -80.5 || longitude == -80.25) &&
      (latitude == 26.25 || latitude == 26.5))
    return kNodata;
  return float(-28.0 + 0.4 * (longitude + 80.0) - 0.3 * (latitude - 26.0));
}

float global_value(double longitude, double latitude) {
  return float(20.0 + 0.1 * longitude - 0.2 * latitude +
               1e-3 * longitude * latitude);
}

// `extra` holds additional request members, each preceded by a comma.
cugeo_proj_resolution *resolve(const std::string &source,
                            const std::string &target,
                            const std::string &directory,
                            const std::string &extra = "") {
  const std::string request = "{\"source\":\"" + source + "\",\"target\":\"" +
                              target + "\",\"resource_directory\":\"" +
                              directory + "\"" + extra + "}";
  cugeo_proj_error error = new_error();
  cugeo_proj_resolution *resolution = nullptr;
  check(cugeo_proj_resolution_create(request.c_str(), 0, 0, nullptr,  &resolution, &error), error,
        "resolve");
  return resolution;
}

struct Rows {
  std::vector<double> x, y, z;
  std::vector<bool> present;
};

struct Result {
  std::vector<double> x, y, z;
  std::vector<uint8_t> status, cause;
  std::vector<bool> valid;
};

std::vector<uint8_t> pack(const std::vector<bool> &bits, size_t bit_offset) {
  std::vector<uint8_t> bytes((bit_offset + bits.size() + 7) / 8 + 1, 0);
  for (size_t row = 0; row < bits.size(); ++row)
    if (bits[row])
      bytes[(bit_offset + row) / 8] |= uint8_t(1u << ((bit_offset + row) % 8));
  return bytes;
}

std::vector<bool> unpack(const std::vector<uint8_t> &bytes, size_t bit_offset,
                         size_t count) {
  std::vector<bool> bits(count);
  for (size_t row = 0; row < count; ++row)
    bits[row] = (bytes[(bit_offset + row) / 8] >> ((bit_offset + row) % 8)) & 1;
  return bits;
}

cugeo_proj_status_buffer status_buffer(uint8_t *data, size_t count) {
  return {sizeof(cugeo_proj_status_buffer), 0, data, count + 1, 0, 1, count};
}

Result host(const cugeo_proj_resolution *resolution, uint32_t axis_order,
            const Rows &rows) {
  const size_t n = rows.x.size();
  cugeo_proj_error error = new_error();
  cugeo_proj_host_transform *transform = nullptr;
  check(cugeo_proj_host_transform_create(resolution, axis_order, 0, 0, nullptr,  &transform,
                                      &error),
        error, "host transform");
  Result result{std::vector<double>(n), std::vector<double>(n),
                std::vector<double>(n), std::vector<uint8_t>(n),
                std::vector<uint8_t>(n), {}};
  std::vector<double> x = rows.x, y = rows.y, z = rows.z;
  std::vector<uint8_t> input_bits = pack(rows.present, 0);
  std::vector<uint8_t> output_bits(input_bits.size(), 0);
  cugeo_proj_bitmap input{sizeof(cugeo_proj_bitmap), 0, input_bits.data(),
                       input_bits.size(), 0, n};
  cugeo_proj_bitmap output{sizeof(cugeo_proj_bitmap), 0, output_bits.data(),
                        output_bits.size(), 0, n};
  cugeo_proj_transform_io_3d io{
      sizeof(io), 0,
      buffer(x.data(), n * 8, 0, 8, n), buffer(y.data(), n * 8, 0, 8, n),
      buffer(z.data(), n * 8, 0, 8, n), buffer(result.x.data(), n * 8, 0, 8, n),
      buffer(result.y.data(), n * 8, 0, 8, n),
      buffer(result.z.data(), n * 8, 0, 8, n), &input, &output,
      {sizeof(cugeo_proj_status_buffer), 0, result.status.data(), n, 0, 1, n},
      nullptr};
  cugeo_proj_status_buffer causes{sizeof(cugeo_proj_status_buffer), 0,
                               result.cause.data(), n, 0, 1, n};
  io.failure_causes = &causes;
  check(cugeo_proj_host_transform_3d(transform, &io, 0, 0, nullptr,  &error),
        error, "host transform rows");
  result.valid = unpack(output_bits, 0, n);
  cugeo_proj_host_transform_release(transform);
  return result;
}

enum class Layout { StructureOfArrays, ArrayOfStructures, Sliced, InPlace };

const char *layout_name(Layout layout) {
  switch (layout) {
    case Layout::StructureOfArrays: return "SoA";
    case Layout::ArrayOfStructures: return "AoS";
    case Layout::Sliced: return "sliced";
    case Layout::InPlace: return "in-place";
  }
  return "?";
}

// Device buffers for one batch in one layout. Coordinates live in one input
// and one output allocation; `stride` and `offset` place each ordinate.
struct DeviceRows {
  size_t n = 0;
  size_t stride = 0;
  size_t offsets[3] = {};
  size_t bit_offset = 0;
  size_t extent = 0;
  uint8_t *input = nullptr;
  uint8_t *output = nullptr;
  uint8_t *status = nullptr;
  uint8_t *cause = nullptr;
  uint8_t *input_bits = nullptr;
  uint8_t *output_bits = nullptr;
  size_t bits_bytes = 0;
  cugeo_proj_bitmap input_bitmap{};
  cugeo_proj_bitmap output_bitmap{};
  cugeo_proj_transform_io_3d io{};
  cugeo_proj_status_buffer causes{};

  DeviceRows(const Rows &rows, Layout layout, cudaStream_t stream) {
    n = rows.x.size();
    const size_t slots = n == 0 ? 1 : n;
    switch (layout) {
      case Layout::ArrayOfStructures:
        stride = 24;
        offsets[0] = 0, offsets[1] = 8, offsets[2] = 16;
        extent = slots * 24;
        bit_offset = 0;
        break;
      case Layout::Sliced:
        stride = 16;
        offsets[0] = 8, offsets[1] = 8 + slots * 16, offsets[2] = 8 + 2 * slots * 16;
        extent = 3 * slots * 16 + 8;
        bit_offset = 5;
        break;
      default:
        stride = 8;
        offsets[0] = 0, offsets[1] = slots * 8, offsets[2] = 2 * slots * 8;
        extent = 3 * slots * 8;
        bit_offset = 0;
    }
    std::vector<uint8_t> host(extent, 0);
    const std::vector<double> *columns[3] = {&rows.x, &rows.y, &rows.z};
    for (int axis = 0; axis < 3; ++axis)
      for (size_t row = 0; row < n; ++row)
        std::memcpy(host.data() + offsets[axis] + row * stride,
                    &(*columns[axis])[row], 8);
    check_cuda(cudaMalloc(&input, extent), "allocate input");
    if (layout == Layout::InPlace) {
      output = input;
    } else {
      check_cuda(cudaMalloc(&output, extent), "allocate output");
      check_cuda(cudaMemsetAsync(output, 0xff, extent, stream), "clear output");
    }
    check_cuda(cudaMemcpyAsync(input, host.data(), extent,
                               cudaMemcpyHostToDevice, stream),
               "upload input");
    check_cuda(cudaMalloc(&status, slots + 1), "allocate status");
    check_cuda(cudaMalloc(&cause, slots + 1), "allocate cause");
    // Device output validity must span whole aligned words.
    std::vector<uint8_t> bits = pack(rows.present, bit_offset);
    bits.resize((bits.size() + 3) / 4 * 4, 0);
    bits_bytes = bits.size();
    check_cuda(cudaMalloc(&input_bits, bits_bytes), "allocate input bits");
    check_cuda(cudaMalloc(&output_bits, bits_bytes), "allocate output bits");
    check_cuda(cudaMemcpyAsync(input_bits, bits.data(), bits_bytes,
                               cudaMemcpyHostToDevice, stream),
               "upload bits");
    check_cuda(cudaMemsetAsync(output_bits, 0xa5, bits_bytes, stream),
               "clear output bits");
    input_bitmap = {sizeof(cugeo_proj_bitmap), 0, input_bits, bits_bytes,
                    bit_offset, n};
    output_bitmap = {sizeof(cugeo_proj_bitmap), 0, output_bits, bits_bytes,
                     bit_offset, n};
    io = {sizeof(io), 0,
          buffer(input, extent, offsets[0], stride, n),
          buffer(input, extent, offsets[1], stride, n),
          buffer(input, extent, offsets[2], stride, n),
          buffer(output, extent, offsets[0], stride, n),
          buffer(output, extent, offsets[1], stride, n),
          buffer(output, extent, offsets[2], stride, n),
          &input_bitmap, &output_bitmap, status_buffer(status, n), nullptr};
    causes = status_buffer(cause, n);
    io.failure_causes = &causes;
  }

  DeviceRows(const DeviceRows &) = delete;
  DeviceRows &operator=(const DeviceRows &) = delete;

  ~DeviceRows() {
    cudaFree(input);
    if (output != input) cudaFree(output);
    cudaFree(status);
    cudaFree(cause);
    cudaFree(input_bits);
    cudaFree(output_bits);
  }

  Result read(cudaStream_t stream) const {
    std::vector<uint8_t> host(extent);
    Result result{std::vector<double>(n), std::vector<double>(n),
                  std::vector<double>(n), std::vector<uint8_t>(n),
                  std::vector<uint8_t>(n), {}};
    std::vector<uint8_t> bits(bits_bytes);
    check_cuda(cudaMemcpyAsync(host.data(), output, extent,
                               cudaMemcpyDeviceToHost, stream),
               "read output");
    if (n != 0) {
      check_cuda(cudaMemcpyAsync(result.status.data(), status, n,
                                 cudaMemcpyDeviceToHost, stream),
                 "read status");
      check_cuda(cudaMemcpyAsync(result.cause.data(), cause, n,
                                 cudaMemcpyDeviceToHost, stream),
                 "read cause");
    }
    check_cuda(cudaMemcpyAsync(bits.data(), output_bits, bits_bytes,
                               cudaMemcpyDeviceToHost, stream),
               "read bits");
    check_cuda(cudaStreamSynchronize(stream), "synchronize reads");
    std::vector<double> *columns[3] = {&result.x, &result.y, &result.z};
    for (int axis = 0; axis < 3; ++axis)
      for (size_t row = 0; row < n; ++row)
        std::memcpy(&(*columns[axis])[row],
                    host.data() + offsets[axis] + row * stride, 8);
    result.valid = unpack(bits, bit_offset, n);
    for (size_t bit = 0; bit < bit_offset; ++bit)
      if (((bits[0] >> bit) & 1) != ((0xa5 >> bit) & 1))
        fail("slice validity", "bits before the slice changed");
    return result;
  }
};

bool same_bits(double a, double b) {
  uint64_t x, y;
  std::memcpy(&x, &a, 8);
  std::memcpy(&y, &b, 8);
  return x == y;
}

// Coordinates are compared with PROJ in metres against the one-micrometre
// contract; statuses, failure causes, and validity must match exactly. Rows
// with non-physical magnitudes, such as 1e308 m heights, test overflow
// classification; their coordinates are compared to a few units in the last
// place instead. Two device executions of one route are compared exactly.
enum class Match { Exact, GeographicMetres, CartesianMetres };

constexpr double kMaximumErrorMetres = 1e-6;
constexpr double kMetresPerDegree = 6378137.0 * 0.017453292519943296;

double worst_error_metres = 0.0;

double error_metres(Match match, const Result &expected, const Result &actual,
                    size_t row) {
  const double dx = std::fabs(actual.x[row] - expected.x[row]);
  const double dy = std::fabs(actual.y[row] - expected.y[row]);
  const double dz = std::fabs(actual.z[row] - expected.z[row]);
  if (match == Match::CartesianMetres) return std::max({dx, dy, dz});
  return std::max({dx * kMetresPerDegree, dy * kMetresPerDegree, dz});
}

// With `own_causes`, `actual` comes from a caller kernel, which reports the
// route's own rejection (cause 2, 3 or 4) where `expected`, a batch or host
// run, classifies the row by PROJ's retry as an implementation limit (6).
void compare(const Result &expected, const Result &actual,
             const std::string &label,
             Match match = Match::GeographicMetres, bool own_causes = false) {
  const size_t n = expected.status.size();
  if (actual.status.size() != n) fail(label.c_str(), "row count differs");
  for (size_t row = 0; row < n; ++row) {
    const std::string where = label + " row " + std::to_string(row);
    if (actual.status[row] != expected.status[row])
      fail(where.c_str(), ("status " + std::to_string(actual.status[row]) +
                           " != PROJ " + std::to_string(expected.status[row]))
                              .c_str());
    const bool retried =
        own_causes &&
        expected.cause[row] ==
            CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS &&
        (actual.cause[row] == CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN ||
         actual.cause[row] == CUGEO_PROJ_ROW_FAILURE_OUTSIDE_GRID ||
         actual.cause[row] == CUGEO_PROJ_ROW_FAILURE_GRID_NODATA);
    if (actual.cause[row] != expected.cause[row] && !retried)
      fail(where.c_str(), ("failure cause " + std::to_string(actual.cause[row]) +
                           " != PROJ " + std::to_string(expected.cause[row]))
                              .c_str());
    if (actual.valid[row] != expected.valid[row])
      fail(where.c_str(), "validity differs");
    if (expected.status[row] == CUGEO_PROJ_ROW_OK && match != Match::Exact) {
      const double error = error_metres(match, expected, actual, row);
      const double magnitude =
          std::max({std::fabs(expected.x[row]), std::fabs(expected.y[row]),
                    std::fabs(expected.z[row])});
      const double allowed =
          std::max(kMaximumErrorMetres,
                   16 * std::numeric_limits<double>::epsilon() * magnitude);
      if (allowed == kMaximumErrorMetres)
        worst_error_metres = std::max(worst_error_metres, error);
      if (!(error <= allowed)) {
        char detail[256];
        std::snprintf(detail, sizeof(detail),
                      "(%.17g, %.17g, %.17g) differs from PROJ "
                      "(%.17g, %.17g, %.17g) by %.3g m",
                      actual.x[row], actual.y[row], actual.z[row],
                      expected.x[row], expected.y[row], expected.z[row], error);
        fail(where.c_str(), detail);
      }
    } else if (expected.status[row] == CUGEO_PROJ_ROW_OK) {
      if (!same_bits(actual.x[row], expected.x[row]) ||
          !same_bits(actual.y[row], expected.y[row]) ||
          !same_bits(actual.z[row], expected.z[row])) {
        char detail[256];
        std::snprintf(detail, sizeof(detail),
                      "(%.17g, %.17g, %.17g) != PROJ (%.17g, %.17g, %.17g)",
                      actual.x[row], actual.y[row], actual.z[row],
                      expected.x[row], expected.y[row], expected.z[row]);
        fail(where.c_str(), detail);
      }
    } else if (!std::isnan(actual.x[row]) || !std::isnan(actual.y[row]) ||
               !std::isnan(actual.z[row])) {
      fail(where.c_str(), "failed row is not quiet NaN");
    }
  }
}

double next_up(double value) {
  return std::nextafter(value, std::numeric_limits<double>::infinity());
}

double next_down(double value) {
  return std::nextafter(value, -std::numeric_limits<double>::infinity());
}

Rows probes(const Grid &grid, uint32_t axis_order,
            const std::vector<double> &heights = {100.0}) {
  std::vector<double> longitudes, latitudes;
  for (uint32_t column = 0; column <= grid.columns; ++column) {
    longitudes.push_back(grid.west + column * grid.step - grid.step / 2.0);
    longitudes.push_back(grid.west + column * grid.step);
  }
  for (uint32_t row = 0; row <= grid.rows; ++row) {
    latitudes.push_back(grid.north - row * grid.step + grid.step / 2.0);
    latitudes.push_back(grid.north - row * grid.step);
  }
  for (double value : {179.9, -179.9, 180.0, -180.0, 190.0, -190.0, 359.0, 540.0,
                       260.0, -460.0, -820.0})
    longitudes.push_back(value);
  const double limit = (1.57079632679489661923 + 1e-12) / 0.017453292519943296;
  for (double value : {90.0, -90.0, 89.99, 95.0, -95.0, limit, -limit,
                       90.0 + 1e-10, -90.0 - 1e-10,
                       std::numeric_limits<double>::max(),
                       -std::numeric_limits<double>::max()})
    latitudes.push_back(value);
  for (auto *values : {&longitudes, &latitudes}) {
    const std::vector<double> base = *values;
    for (double value : base) {
      values->push_back(next_up(value));
      values->push_back(next_down(value));
    }
  }
  Rows rows;
  for (double longitude : longitudes)
    for (double latitude : latitudes) {
      const bool native = axis_order == CUGEO_PROJ_AXIS_ORDER_NATIVE;
      rows.x.push_back(native ? latitude : longitude);
      rows.y.push_back(native ? longitude : latitude);
      rows.z.push_back(heights[rows.z.size() % heights.size()]);
      rows.present.push_back(true);
    }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  for (auto row : {std::vector<double>{nan, 0.0, 0.0},
                   std::vector<double>{0.0, 0.0, infinity},
                   std::vector<double>{0.5, 0.5, -infinity}}) {
    rows.x.push_back(row[0]);
    rows.y.push_back(row[1]);
    rows.z.push_back(row[2]);
    rows.present.push_back(true);
  }
  for (int k = 0; k < 3; ++k) {
    rows.x.push_back(0.25);
    rows.y.push_back(0.25);
    rows.z.push_back(1.0);
    rows.present.push_back(false);
  }
  return rows;
}

struct Route {
  cugeo_proj_route_prepared *prepared = nullptr;
  cugeo_proj_route_workspace *workspace = nullptr;
};

Route prepare(const cugeo_proj_resolution *resolution, uint32_t axis_order,
              CUcontext context, size_t rows) {
  cugeo_proj_error error = new_error();
  Route route;
  check(cugeo_proj_route_prepare_cuda(resolution, axis_order,
                                   reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                                   &route.prepared, &error),
        error, "prepare route");
  check(cugeo_proj_route_workspace_create(route.prepared, rows, 0, 0, nullptr,  &route.workspace,
                                       &error),
        error, "create route workspace");
  return route;
}

void release(Route &route) {
  cugeo_proj_route_workspace_release(route.workspace);
  cugeo_proj_route_prepared_release(route.prepared);
}

Result run(Route &route, const Rows &rows, Layout layout, cudaStream_t stream) {
  DeviceRows device(rows, layout, stream);
  cugeo_proj_error error = new_error();
  cugeo_proj_route_execution *execution = nullptr;
  check(cugeo_proj_route_enqueue(route.prepared, route.workspace, &device.io,
                              reinterpret_cast<uintptr_t>(stream), &execution,
                              &error),
        error, "enqueue route");
  check(cugeo_proj_route_execution_wait(execution, &error), error, "wait route");
  cugeo_proj_route_execution_release(execution);
  return device.read(stream);
}

namespace device = cugeo::proj::experimental::device_v1;

__global__ void caller_kernel(device::route_view route,
                              const device::coordinate3d *input,
                              const uint8_t *present, device::result3d *output,
                              size_t count) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < count) output[row] = device::transform(route, input[row], present[row]);
}

// Device buffers for a caller kernel that reads coordinates and writes
// results without intermediate coordinate buffers.
struct CallerRows {
  size_t n = 0;
  device::coordinate3d *input = nullptr;
  uint8_t *present = nullptr;
  device::result3d *output = nullptr;

  explicit CallerRows(size_t count) : n(count) {
    const size_t slots = n == 0 ? 1 : n;
    check_cuda(cudaMalloc(&input, slots * sizeof(*input)), "allocate input");
    check_cuda(cudaMalloc(&present, slots), "allocate presence");
    check_cuda(cudaMalloc(&output, slots * sizeof(*output)), "allocate output");
  }

  CallerRows(const CallerRows &) = delete;
  CallerRows &operator=(const CallerRows &) = delete;

  ~CallerRows() {
    cudaFree(input);
    cudaFree(present);
    cudaFree(output);
  }

  void upload(const Rows &rows, cudaStream_t stream) {
    std::vector<device::coordinate3d> coordinates(n);
    std::vector<uint8_t> flags(n);
    for (size_t row = 0; row < n; ++row) {
      coordinates[row] = {rows.x[row], rows.y[row], rows.z[row]};
      flags[row] = rows.present[row];
    }
    check_cuda(cudaMemcpyAsync(input, coordinates.data(),
                               n * sizeof(*input), cudaMemcpyHostToDevice,
                               stream),
               "upload caller input");
    check_cuda(cudaMemcpyAsync(present, flags.data(), n,
                               cudaMemcpyHostToDevice, stream),
               "upload caller presence");
    check_cuda(cudaMemsetAsync(output, 0xff, n * sizeof(*output), stream),
               "clear caller output");
  }

  void launch(const device::route_view &route, cudaStream_t stream) {
    if (n == 0) return;
    caller_kernel<<<static_cast<unsigned>((n + 127) / 128), 128, 0, stream>>>(
        route, input, present, output, n);
    check_cuda(cudaGetLastError(), "launch caller kernel");
  }

  Result read(cudaStream_t stream) const {
    std::vector<device::result3d> results(n);
    check_cuda(cudaMemcpyAsync(results.data(), output, n * sizeof(*output),
                               cudaMemcpyDeviceToHost, stream),
               "read caller output");
    check_cuda(cudaStreamSynchronize(stream), "synchronize caller output");
    Result result;
    for (const device::result3d &row : results) {
      result.x.push_back(row.coordinate.x);
      result.y.push_back(row.coordinate.y);
      result.z.push_back(row.coordinate.z);
      result.status.push_back(static_cast<uint8_t>(row.status));
      result.cause.push_back(row.failure);
      result.valid.push_back(row.output_valid != 0);
    }
    return result;
  }
};

Result caller(const cugeo_proj_route_prepared *prepared, const Rows &rows,
              cudaStream_t stream) {
  const device::route_lease lease = device::route_lease::acquire(prepared);
  CallerRows device_rows(rows.x.size());
  device_rows.upload(rows, stream);
  device_rows.launch(lease.view(), stream);
  return device_rows.read(stream);
}


__global__ void cartesian_kernel(const device::coordinate3d *input,
                                device::result3d *output, size_t count,
                                bool inverse) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  constexpr double radians = 0.017453292519943295;
  constexpr double a = 6378137.0, f = 1.0 / 298.257223563, es = f * (2.0 - f);
  const cugeo_proj_device_route_cartesian_v1 ellipsoid{
      a, es, 1.0 / a, 1.0 - f, es / (1.0 - es)};
  auto point = input[row];
  if (inverse) {
    point = device::geodetic(ellipsoid, point);
    point.x /= radians;
    point.y /= radians;
  } else {
    point.x *= radians;
    point.y *= radians;
    point = device::cartesian(ellipsoid, point);
  }
  output[row] = {point, device::row_status::ok, 1, 0, {0, 0, 0, 0, 0}};
}

void run_cartesian_primitives(cudaStream_t stream, const std::string &directory) {
  Rows rows;
  for (double longitude : {-180.0, -123.5, 0.0, 120.0, 180.0})
    for (double latitude : {-90.0, -89.999, 0.0, 47.0, 89.999, 90.0})
      for (double height : {-100.0, 0.0, 9000.0, 700000.0}) {
        rows.x.push_back(longitude);
        rows.y.push_back(latitude);
        rows.z.push_back(height);
        rows.present.push_back(true);
      }
  for (bool inverse : {false, true}) {
    auto *resolution = resolve(inverse ? "EPSG:4978" : "EPSG:4979",
                               inverse ? "EPSG:4979" : "EPSG:4978", directory);
    const Result expected = host(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, rows);
    CallerRows device_rows(rows.x.size());
    device_rows.upload(rows, stream);
    cartesian_kernel<<<static_cast<unsigned>((rows.x.size() + 127) / 128), 128, 0, stream>>>(
        device_rows.input, device_rows.output, rows.x.size(), inverse);
    check_cuda(cudaGetLastError(), "launch cartesian primitives");
    compare(expected, device_rows.read(stream), "device cartesian primitive",
            inverse ? Match::GeographicMetres : Match::CartesianMetres);
    std::printf("Device cartesian primitive: %zu %s rows versus host PROJ\n",
                rows.x.size(), inverse ? "inverse" : "forward");
    rows = {expected.x, expected.y, expected.z, expected.valid};
    cugeo_proj_resolution_release(resolution);
  }
}

struct Case {
  Match match = Match::GeographicMetres;
  std::string extra;
  std::vector<double> heights{100.0};
  // Replaces the probes when set.
  const Rows *rows = nullptr;
};

void run_route_cases(CUcontext context, cudaStream_t stream,
                     const std::string &directory, const Grid &probe_grid,
                     const char *source, const char *target,
                     const Case &options = Case{}) {
  cugeo_proj_resolution *resolution =
      resolve(source, target, directory, options.extra);
  for (uint32_t axis_order :
       {uint32_t(CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY), uint32_t(CUGEO_PROJ_AXIS_ORDER_NATIVE)}) {
    const Rows rows = options.rows != nullptr
                          ? *options.rows
                          : probes(probe_grid, axis_order, options.heights);
    const Result expected = host(resolution, axis_order, rows);
    Route route = prepare(resolution, axis_order, context, rows.x.size());
    for (Layout layout : {Layout::StructureOfArrays, Layout::ArrayOfStructures,
                          Layout::Sliced, Layout::InPlace}) {
      const std::string label = std::string(source) + " -> " + target + " " +
                                (axis_order ? "native " : "always_xy ") +
                                layout_name(layout);
      compare(expected, run(route, rows, layout, stream), label, options.match);
    }
    const Result batch = run(route, rows, Layout::StructureOfArrays, stream);
    const Result called = caller(route.prepared, rows, stream);
    compare(expected, called,
            std::string(source) + " -> " + target +
                (axis_order ? " native" : " always_xy") +
                " caller kernel against PROJ",
            options.match, true);
    compare(batch, called,
            std::string(source) + " -> " + target +
                (axis_order ? " native" : " always_xy") +
                " caller kernel against batch",
            Match::Exact, true);
    size_t transformed = 0;
    for (uint8_t status : expected.status) transformed += status == CUGEO_PROJ_ROW_OK;
    if (transformed < 100) fail(source, "too few transformed rows");
    release(route);
  }
  cugeo_proj_resolution_release(resolution);
}

void run_lifecycle(CUcontext context, cudaStream_t stream,
                   const std::string &directory) {
  cugeo_proj_resolution *resolution =
      resolve("EPSG:4326+5773", "EPSG:4979", directory);
  const Rows rows = probes(kRegional, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY);
  const Result expected = host(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, rows);
  cugeo_proj_error error = new_error();

  // Explain reports the grid resources and device memory.
  Route route = prepare(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, context,
                        rows.x.size());
  size_t required = 0;
  check(cugeo_proj_route_explain(route.prepared, nullptr, 0, &required, &error),
        error, "explain size");
  std::string explain(required, '\0');
  check(cugeo_proj_route_explain(route.prepared, explain.data(), required,
                              &required, &error),
        error, "explain");
  for (const char *field : {"\"grid_sample_bytes\": 100", "\"sha256\"",
                            "\"interpolation\": \"bilinear\"",
                            "\"sample_type\": \"float32\""})
    if (explain.find(field) == std::string::npos)
      fail("explain lacks", field);

  // A second enqueue on a busy workspace is rejected; releasing the prepared
  // route while work is pending keeps its grids alive.
  DeviceRows device(rows, Layout::StructureOfArrays, stream);
  cugeo_proj_route_execution *execution = nullptr;
  check(cugeo_proj_route_enqueue(route.prepared, route.workspace, &device.io,
                              reinterpret_cast<uintptr_t>(stream), &execution,
                              &error),
        error, "enqueue lifecycle");
  cugeo_proj_route_execution *second = nullptr;
  expect(CUGEO_PROJ_WORKSPACE_BUSY,
         cugeo_proj_route_enqueue(route.prepared, route.workspace, &device.io,
                               reinterpret_cast<uintptr_t>(stream), &second,
                               &error),
         error, "busy workspace");
  if (second != nullptr) fail("busy enqueue", "returned an execution");
  cugeo_proj_route_prepared *prepared = route.prepared;
  cugeo_proj_route_prepared_release(prepared);
  int complete = 0;
  check(cugeo_proj_route_execution_query(execution, &complete, &error), error,
        "query");
  check(cugeo_proj_route_execution_wait(execution, &error), error, "wait");
  cugeo_proj_route_execution_release(execution);
  compare(expected, device.read(stream), "released prepared route");
  cugeo_proj_route_workspace_release(route.workspace);

  // Concurrent workspaces on independent streams.
  route = prepare(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, context,
                  rows.x.size());
  cugeo_proj_route_workspace *other_workspace = nullptr;
  check(cugeo_proj_route_workspace_create(route.prepared, rows.x.size(), 0, 0, nullptr,
                                       &other_workspace, &error),
        error, "second workspace");
  cudaStream_t other_stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&other_stream, cudaStreamNonBlocking),
             "second stream");
  {
    DeviceRows first(rows, Layout::ArrayOfStructures, stream);
    DeviceRows other(rows, Layout::Sliced, other_stream);
    cugeo_proj_route_execution *first_execution = nullptr;
    cugeo_proj_route_execution *other_execution = nullptr;
    check(cugeo_proj_route_enqueue(route.prepared, route.workspace, &first.io,
                                reinterpret_cast<uintptr_t>(stream),
                                &first_execution, &error),
          error, "concurrent enqueue");
    check(cugeo_proj_route_enqueue(route.prepared, other_workspace, &other.io,
                                reinterpret_cast<uintptr_t>(other_stream),
                                &other_execution, &error),
          error, "concurrent enqueue on second stream");
    check(cugeo_proj_route_execution_wait(other_execution, &error), error,
          "wait second");
    check(cugeo_proj_route_execution_wait(first_execution, &error), error,
          "wait first");
    cugeo_proj_route_execution_release(first_execution);
    cugeo_proj_route_execution_release(other_execution);
    compare(expected, first.read(stream), "concurrent first");
    compare(expected, other.read(other_stream), "concurrent second");
  }

  // Zero rows, one row, and capacity.
  {
    Rows empty;
    DeviceRows none(empty, Layout::StructureOfArrays, stream);
    cugeo_proj_route_execution *none_execution = nullptr;
    none.io.failure_causes = nullptr;
    check(cugeo_proj_route_enqueue(route.prepared, route.workspace, &none.io,
                                reinterpret_cast<uintptr_t>(stream),
                                &none_execution, &error),
          error, "zero-row enqueue");
    check(cugeo_proj_route_execution_wait(none_execution, &error), error,
          "zero-row wait");
    cugeo_proj_route_execution_release(none_execution);
    Rows one{{rows.x[40]}, {rows.y[40]}, {rows.z[40]}, {true}};
    const Result one_expected = host(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, one);
    compare(one_expected, run(route, one, Layout::Sliced, stream), "one row");
    cugeo_proj_route_workspace *small = nullptr;
    check(cugeo_proj_route_workspace_create(route.prepared, 2, 0, 0, nullptr,  &small, &error),
          error, "small workspace");
    DeviceRows many(rows, Layout::StructureOfArrays, stream);
    cugeo_proj_route_execution *rejected = nullptr;
    expect(CUGEO_PROJ_BUFFER_ERROR,
           cugeo_proj_route_enqueue(route.prepared, small, &many.io,
                                 reinterpret_cast<uintptr_t>(stream), &rejected,
                                 &error),
           error, "capacity");
    // A partial overlap between an output and an input is rejected.
    cugeo_proj_transform_io_3d overlapping = many.io;
    overlapping.out_y = overlapping.x;
    expect(CUGEO_PROJ_BUFFER_ERROR,
           cugeo_proj_route_enqueue(route.prepared, route.workspace, &overlapping,
                                 reinterpret_cast<uintptr_t>(stream),
                                 &rejected, &error),
           error, "overlap");
    // Failure causes may not share bytes with the row statuses.
    cugeo_proj_status_buffer shared_causes = many.io.status;
    cugeo_proj_transform_io_3d causes_on_status = many.io;
    causes_on_status.failure_causes = &shared_causes;
    expect(CUGEO_PROJ_BUFFER_ERROR,
           cugeo_proj_route_enqueue(route.prepared, route.workspace,
                                 &causes_on_status,
                                 reinterpret_cast<uintptr_t>(stream), &rejected,
                                 &error),
           error, "failure causes overlap status");
    // A partial output validity byte needs its aligned word inside the extent.
    uint8_t *unaligned_bits = nullptr;
    check_cuda(cudaMalloc(&unaligned_bits, many.bits_bytes + 4),
               "allocate unaligned bits");
    cugeo_proj_bitmap unaligned = {sizeof(cugeo_proj_bitmap), 0, unaligned_bits + 1,
                                many.bits_bytes + 3, 1, rows.x.size()};
    cugeo_proj_transform_io_3d unaligned_output = many.io;
    unaligned_output.output_validity = &unaligned;
    expect(CUGEO_PROJ_BUFFER_ERROR,
           cugeo_proj_route_enqueue(route.prepared, route.workspace,
                                 &unaligned_output,
                                 reinterpret_cast<uintptr_t>(stream), &rejected,
                                 &error),
           error, "output validity word outside its extent");
    check_cuda(cudaFree(unaligned_bits), "free unaligned bits");
    // Host memory is not device memory of the context.
    if (cuda_api_error_probe("route enqueue of a host pointer")) {
      std::vector<double> host_x(rows.x);
      cugeo_proj_transform_io_3d host_input = many.io;
      host_input.x = buffer(host_x.data(), host_x.size() * 8, 0, 8, host_x.size());
      expect(CUGEO_PROJ_CUDA_ERROR,
             cugeo_proj_route_enqueue(route.prepared, route.workspace, &host_input,
                                   reinterpret_cast<uintptr_t>(stream),
                                   &rejected, &error),
             error, "host pointer");
    }
    cugeo_proj_route_workspace_release(small);
  }

  // Graph capture: two replays read the current device inputs.
  {
    DeviceRows captured(rows, Layout::StructureOfArrays, stream);
    check_cuda(cudaStreamSynchronize(stream), "synchronize before capture");
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
               "begin capture");
    cugeo_proj_route_execution *capture_execution = nullptr;
    check(cugeo_proj_route_enqueue(route.prepared, route.workspace, &captured.io,
                                reinterpret_cast<uintptr_t>(stream),
                                &capture_execution, &error),
          error, "capture enqueue");
    cudaGraph_t graph = nullptr;
    check_cuda(cudaStreamEndCapture(stream, &graph), "end capture");
    cudaGraphExec_t graph_execution = nullptr;
    check_cuda(cudaGraphInstantiate(&graph_execution, graph, 0), "instantiate");
    for (int replay = 0; replay < 2; ++replay) {
      check_cuda(cudaGraphLaunch(graph_execution, stream), "launch graph");
      check(cugeo_proj_route_execution_wait(capture_execution, &error), error,
            "wait graph");
      compare(expected, captured.read(stream), "graph replay");
    }
    check_cuda(cudaGraphExecDestroy(graph_execution), "destroy graph exec");
    check_cuda(cudaGraphDestroy(graph), "destroy graph");
    cugeo_proj_route_execution_release(capture_execution);
  }

  // A stream and context that do not match the prepared context.
  {
    DeviceRows mismatched(rows, Layout::StructureOfArrays, stream);
    check_cuda(cudaStreamSynchronize(stream), "synchronize before context switch");
    CUdevice device_handle = 0;
    CUcontext other_context = nullptr;
    if (cuCtxGetDevice(&device_handle) != CUDA_SUCCESS ||
        cuCtxCreate(&other_context, nullptr, CU_CTX_SCHED_AUTO, device_handle) != CUDA_SUCCESS)
      fail("create second context", nullptr);
    cugeo_proj_route_execution *rejected = nullptr;
    expect(CUGEO_PROJ_CUDA_ERROR,
           cugeo_proj_route_enqueue(route.prepared, route.workspace,
                                 &mismatched.io,
                                 reinterpret_cast<uintptr_t>(stream), &rejected,
                                 &error),
           error, "context mismatch");
    cugeo_proj_route_prepared *wrong = nullptr;
    expect(CUGEO_PROJ_CUDA_ERROR,
           cugeo_proj_route_prepare_cuda(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                                      reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                                      &wrong, &error),
           error, "prepare in a non-current context");
    if (cuCtxDestroy(other_context) != CUDA_SUCCESS ||
        cuCtxSetCurrent(context) != CUDA_SUCCESS)
      fail("restore context", nullptr);
  }

  cugeo_proj_route_workspace_release(other_workspace);
  check_cuda(cudaStreamDestroy(other_stream), "destroy second stream");
  release(route);
  cugeo_proj_resolution_release(resolution);
}

void run_record_checks(CUcontext context, const std::string &directory) {
  cugeo_proj_resolution *resolution =
      resolve("EPSG:4326+5773", "EPSG:4979", directory);
  cugeo_proj_error error = new_error();
  size_t required = 0;
  check(cugeo_proj_resolution_record(resolution, nullptr, 0, &required, &error),
        error, "record size");
  std::string record(required, '\0');
  check(cugeo_proj_resolution_record(resolution, record.data(), required,
                                  &required, &error),
        error, "record");
  cugeo_proj_resolution *loaded = nullptr;
  check(cugeo_proj_resolution_load_record(record.c_str(), directory.c_str(),
                                       &loaded, &error),
        error, "load record");
  write_grid(directory + "/us_nga_egm96_15.tif", kRegional,
             [](double, double) { return 1.0f; });
  cugeo_proj_route_prepared *prepared = nullptr;
  expect(CUGEO_PROJ_UNSUPPORTED,
         cugeo_proj_route_prepare_cuda(loaded, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                                    reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                                    &prepared, &error),
         error, "changed grid after record load");
  if (std::strstr(error.message, "the record requires") == nullptr)
    fail("changed grid message", error.message);
  cugeo_proj_resolution_release(loaded);
  cugeo_proj_resolution_release(resolution);
}

}  // namespace

Rows raised(const Rows &rows, double metres) {
  Rows result = rows;
  for (double &z : result.z) z += metres;
  return result;
}

// A grid that declares a decoded footprint beyond host memory fails route
// preparation with INTERNAL_ERROR before its storage is committed; the
// process then prepares the same resolution with a valid grid.
void run_host_memory_checks(CUcontext context) {
  const std::string directory = temporary_directory("route-host-memory");
  const std::string path = directory + "/us_nga_egm96_15.tif";
  write_grid(path, kRegional, regional_value);
  cugeo_proj_resolution *resolution =
      resolve("EPSG:4326+5773", "EPSG:4979", directory);
  write_declared_grid(path, Grid{kRegional.west, kRegional.north, 1e-6,
                                 1u << 24, 1u << 24});
  cugeo_proj_error error = new_error();
  cugeo_proj_route_prepared *prepared = nullptr;
  expect(CUGEO_PROJ_INTERNAL_ERROR,
         cugeo_proj_route_prepare_cuda(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                                    reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                                    &prepared, &error),
         error, "grid footprint beyond host memory");
  if (prepared != nullptr ||
      std::strstr(error.message, "bytes of host memory are available") == nullptr)
    fail("grid footprint message", error.message);
  write_grid(path, kRegional, regional_value);
  check(cugeo_proj_route_prepare_cuda(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                                   reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                                   &prepared, &error),
        error, "prepare after a host memory refusal");
  cugeo_proj_route_prepared_release(prepared);
  cugeo_proj_resolution_release(resolution);
  remove_directory(directory);
}

void run_caller_lifecycle(CUcontext context, const std::string &directory) {
  cugeo_proj_resolution *resolution =
      resolve("EPSG:4326+5773", "EPSG:4979", directory);
  const Rows rows = probes(kRegional, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY);
  const Result expected = host(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, rows);
  cugeo_proj_error error = new_error();

  cugeo_proj_device_route_view_v1 view{};
  cugeo_proj_device_route_lease_v1 *native = nullptr;
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_experimental_device_route_lease_v1(nullptr, &view, &native,
                                                    &error),
         error, "lease without a prepared route");
  cugeo_proj_experimental_device_route_lease_release_v1(nullptr);

  Route route = prepare(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, context,
                        rows.x.size());
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_experimental_device_route_lease_v1(route.prepared, nullptr,
                                                    &native, &error),
         error, "lease without a view");
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_experimental_device_route_lease_v1(route.prepared, &view,
                                                    nullptr, &error),
         error, "lease without a lease output");

  // The lease keeps the device tables alive after the prepared route and its
  // workspace are released.
  device::route_lease lease = device::route_lease::acquire(route.prepared);
  release(route);
  const cugeo_proj_device_route_view_v1 &described = lease.view().native();
  if (described.context != reinterpret_cast<uintptr_t>(context) ||
      described.step_count == 0 || described.grid_count != 1 ||
      described.api_version != CUGEO_PROJ_DEVICE_ROUTE_API_VERSION)
    fail("device route view", "does not describe the prepared route");

  // Caller kernels on independent streams share one lease.
  cudaStream_t first = nullptr, second = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&first, cudaStreamNonBlocking),
             "create first stream");
  check_cuda(cudaStreamCreateWithFlags(&second, cudaStreamNonBlocking),
             "create second stream");
  const Rows higher = raised(rows, 25.0);
  const Result expected_higher =
      host(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, higher);
  {
    CallerRows a(rows.x.size()), b(rows.x.size());
    a.upload(rows, first);
    b.upload(higher, second);
    a.launch(lease.view(), first);
    b.launch(lease.view(), second);
    compare(expected, a.read(first), "caller kernel on the first stream",
            Match::GeographicMetres, true);
    compare(expected_higher, b.read(second), "caller kernel on the second stream",
            Match::GeographicMetres, true);
  }

  // A captured caller kernel reads the current inputs on every replay. The
  // lease outlives the graph.
  {
    device::route_lease moved = std::move(lease);
    CallerRows captured(rows.x.size());
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t instance = nullptr;
    check_cuda(cudaStreamBeginCapture(first, cudaStreamCaptureModeThreadLocal),
               "begin capture");
    captured.launch(moved.view(), first);
    check_cuda(cudaStreamEndCapture(first, &graph), "end capture");
    check_cuda(cudaGraphInstantiate(&instance, graph, 0), "instantiate graph");
    for (double metres : {0.0, 25.0, -40.0}) {
      const Rows replay_rows = raised(rows, metres);
      captured.upload(replay_rows, first);
      check_cuda(cudaGraphLaunch(instance, first), "replay graph");
      compare(host(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, replay_rows),
              captured.read(first), "caller kernel graph replay", Match::GeographicMetres,
              true);
    }
    check_cuda(cudaGraphExecDestroy(instance), "destroy graph instance");
    check_cuda(cudaGraphDestroy(graph), "destroy graph");
  }
  check_cuda(cudaStreamDestroy(first), "destroy first stream");
  check_cuda(cudaStreamDestroy(second), "destroy second stream");
  cugeo_proj_resolution_release(resolution);
}

// Rows of WGS 84 to NAD83 run the candidate PROJ picks for each of them. Such
// a route has no device-callable form, and the resolution has no record.
void run_row_choice_checks(CUcontext context, const std::string &directory) {
  cugeo_proj_resolution *resolution = resolve("EPSG:4326", "EPSG:4269", directory);
  cugeo_proj_error error = new_error();
  size_t required = 0;
  expect(CUGEO_PROJ_UNSUPPORTED,
         cugeo_proj_resolution_record(resolution, nullptr, 0, &required, &error),
         error, "record of a row choice");
  Route route = prepare(resolution, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, context, 4);
  cugeo_proj_device_route_view_v1 view{};
  cugeo_proj_device_route_lease_v1 *lease = nullptr;
  expect(CUGEO_PROJ_UNSUPPORTED,
         cugeo_proj_experimental_device_route_lease_v1(route.prepared, &view,
                                                    &lease, &error),
         error, "lease of a row choice");
  if (lease != nullptr || view.steps != nullptr)
    fail("refused lease", "left a lease or view");
  release(route);
  cugeo_proj_resolution_release(resolution);
}

int main() {
  const cugeo_proj_test::FailureScope scope("Route runtime failure:");
  if (cuInit(0) != CUDA_SUCCESS) {
    std::puts("UNTESTED: CUDA driver initialization failed");
    return 77;
  }
  int count = 0;
  if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count == 0) {
    std::puts("UNTESTED: no CUDA device");
    return 77;
  }
  CUdevice device = 0;
  CUcontext context = nullptr;
  if (cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
      cuCtxSetCurrent(context) != CUDA_SUCCESS) {
    std::puts("UNTESTED: CUDA primary context unavailable");
    return 77;
  }
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create stream");

  const std::string regional = temporary_directory("route-regional");
  write_grid(regional + "/us_nga_egm96_15.tif", kRegional, regional_value);
  run_route_cases(context, stream, regional, kRegional, "EPSG:4326+5773",
                  "EPSG:4979");
  run_route_cases(context, stream, regional, kRegional, "EPSG:4979",
                  "EPSG:4326+5773");

  const std::string global = temporary_directory("route-global");
  write_grid(global + "/us_nga_egm96_15.tif", kGlobal, global_value);
  run_cartesian_primitives(stream, global);
  run_route_cases(context, stream, global, kGlobal, "EPSG:4326+5773",
                  "EPSG:4979");
  run_route_cases(context, stream, global, kGlobal, "EPSG:4979",
                  "EPSG:4326+5773");

  const std::string two_grid = temporary_directory("route-two-grid");
  write_grid(two_grid + "/us_nga_egm96_15.tif", kGlobal, global_value);
  write_grid(two_grid + "/us_nga_egm08_25.tif", kRegional, regional_value);
  run_route_cases(context, stream, two_grid, kRegional, "EPSG:4326+5773",
                  "EPSG:4326+3855");
  run_route_cases(context, stream, two_grid, kRegional, "EPSG:4326+3855",
                  "EPSG:4326+5773");

  const double max = std::numeric_limits<double>::max();
  const std::vector<double> extreme_heights{-1e7,  -200000.0, 0.0,
                                            9000.0, 1e308,    max};
  Case geocentric;
  geocentric.match = Match::CartesianMetres;
  geocentric.heights = extreme_heights;
  run_route_cases(context, stream, global, kGlobal, "EPSG:4979", "EPSG:4978",
                  geocentric);
  Rows cartesian;
  {
    cugeo_proj_resolution *forward = resolve("EPSG:4979", "EPSG:4978", global);
    const Rows geodetic =
        probes(kGlobal, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, extreme_heights);
    const Result points = host(forward, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, geodetic);
    for (size_t row = 0; row < points.status.size(); ++row) {
      if (points.status[row] != CUGEO_PROJ_ROW_OK) continue;
      cartesian.x.push_back(points.x[row]);
      cartesian.y.push_back(points.y[row]);
      cartesian.z.push_back(points.z[row]);
      cartesian.present.push_back(true);
    }
    for (auto point : {std::vector<double>{0.0, 0.0, 0.0},
                       std::vector<double>{6378137.0, 0.0, 0.0},
                       std::vector<double>{0.0, 0.0, -6356752.314245179},
                       std::vector<double>{max, 0.0, 0.0},
                       std::vector<double>{-max, -max, max}}) {
      cartesian.x.push_back(point[0]);
      cartesian.y.push_back(point[1]);
      cartesian.z.push_back(point[2]);
      cartesian.present.push_back(true);
    }
    cugeo_proj_resolution_release(forward);
  }
  Case inverse_geocentric;
  inverse_geocentric.match = Match::GeographicMetres;
  inverse_geocentric.rows = &cartesian;
  run_route_cases(context, stream, global, kGlobal, "EPSG:4978", "EPSG:4979",
                  inverse_geocentric);

  const std::string florida = temporary_directory("route-frame");
  write_grid(florida + "/us_noaa_g2018u0.tif", kFlorida, florida_value);
  Case frame;
  frame.match = Match::GeographicMetres;
  frame.extra =
      ",\"area_of_interest\":[-83,24,-78,29],"
      "\"epoch\":{\"choice\":\"supplied\","
      "\"decimal_year\":\"2006.0429245276637\"}";
  frame.heights = {0.0, 10.0, -30.0, 4000.0, 1e308, max};
  run_route_cases(context, stream, florida, kFlorida, "EPSG:6318+5703",
                  "EPSG:9754", frame);
  run_route_cases(context, stream, florida, kFlorida, "EPSG:9754",
                  "EPSG:6318+5703", frame);
  // PROJ picks NAD83(CSRS) to WGS 84 (2) only in its area, so rows outside
  // it, and at longitudes that normalize outside it, fail with OUT_OF_DOMAIN.
  run_route_cases(context, stream, regional, kCanada, "EPSG:4979", "EPSG:4955");
  run_route_cases(context, stream, regional, kCanada, "EPSG:4955", "EPSG:4979");
  std::printf("Route runtime: maximum coordinate difference from PROJ %.3g m\n",
              worst_error_metres);

  run_lifecycle(context, stream, regional);
  run_caller_lifecycle(context, regional);
  run_record_checks(context, regional);
  run_host_memory_checks(context);
  run_row_choice_checks(context, regional);

  remove_directory(regional);
  remove_directory(global);
  remove_directory(two_grid);
  remove_directory(florida);
  check_cuda(cudaStreamDestroy(stream), "destroy stream");
  cuDevicePrimaryCtxRelease(device);
  std::puts("Route runtime: PASS");
  return 0;
}
