// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/proj.h"
#include "support/cuda_harness.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using cugeo_proj_test::buffer;
using cugeo_proj_test::check;
using cugeo_proj_test::check_cuda;
using cugeo_proj_test::complete_device_writes;
using cugeo_proj_test::check_driver;
using cugeo_proj_test::contiguous;
using cugeo_proj_test::contiguous_status;
using cugeo_proj_test::fail;
using cugeo_proj_test::statuses;

constexpr double kA = 6378137.0;
constexpr double kE2 = 0.0066943799901413165;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kToleranceMetres = 1e-6;
constexpr size_t kBitOffset = 3;
constexpr double kWgs84NormalizedMeridionalPole = 0x1.917334840964bp+0;
double maximum_error_metres = 0.0;

struct Rows {
  std::vector<double> x;
  std::vector<double> y;
  std::vector<bool> valid;
};

struct HostResult {
  std::vector<double> x;
  std::vector<double> y;
  std::vector<uint8_t> status;
  std::vector<uint8_t> validity;
};

struct Pair {
  double x;
  double y;
  double guard;
};

struct StatusSlot {
  uint8_t value;
  uint8_t guard;
};

cugeo_proj_plan* make_plan(uint32_t source, uint32_t target,
                        cugeo_proj_error* error) {
  cugeo_proj_plan_options options{sizeof(cugeo_proj_plan_options), source, target, 2,
                               1, 0, 0, 0};
  cugeo_proj_plan* plan = nullptr;
  check(cugeo_proj_plan_create(&options, 0, 0, nullptr,  &plan, error), *error, "plan create");
  return plan;
}

size_t untested_pairs = 0;

// A pair whose registered minimum PROJ exceeds the runtime PROJ cannot run on
// this machine. Report it as untested instead of failing later cases.
bool requires_newer_proj(uint32_t source, uint32_t target, CUcontext context) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* plan = make_plan(source, target, &error);
  cugeo_proj_prepared* prepared = nullptr;
  const cugeo_proj_error_code result = cugeo_proj_prepare_cuda(
      plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,  &prepared, &error);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
  if (result == CUGEO_PROJ_SUCCESS) return false;
  if (result == CUGEO_PROJ_PROJ_VERSION_REQUIRED) {
    std::printf("UNTESTED: EPSG:%u -> EPSG:%u: %s\n", source, target,
                error.message);
    ++untested_pairs;
    return true;
  }
  fail("prepare runtime PROJ probe", error.message);
}

cugeo_proj_plan* make_crs_plan(const char* source, const char* target,
                            cugeo_proj_error* error) {
  cugeo_proj_crs_plan_options options{sizeof(cugeo_proj_crs_plan_options), source,
                                   target, 2, 1, 0, 0, 0};
  cugeo_proj_plan* plan = nullptr;
  check(cugeo_proj_plan_create_crs(&options, 0, 0, nullptr,  &plan, error), *error,
        "CRS-string plan create");
  return plan;
}

size_t validity_bytes(size_t count) {
  return ((kBitOffset + count + 7) / 8 + 3) / 4 * 4;
}

std::vector<uint8_t> input_validity(const Rows& rows) {
  std::vector<uint8_t> bits(validity_bytes(rows.x.size()), 0);
  for (size_t i = 0; i < rows.x.size(); ++i) {
    if (rows.valid[i]) bits[(kBitOffset + i) / 8] |= 1u << ((kBitOffset + i) % 8);
  }
  return bits;
}

bool valid_at(const std::vector<uint8_t>& bits, size_t row) {
  const size_t bit = kBitOffset + row;
  return ((bits[bit / 8] >> (bit % 8)) & 1u) != 0;
}

HostResult host_oracle(cugeo_proj_plan* plan, const Rows& rows,
                       cugeo_proj_error* error) {
  const size_t count = rows.x.size();
  HostResult result{std::vector<double>(count), std::vector<double>(count),
                    std::vector<uint8_t>(count),
                    std::vector<uint8_t>(validity_bytes(count), 0xa5)};
  std::vector<uint8_t> input = input_validity(rows);
  cugeo_proj_bitmap input_bitmap{sizeof(cugeo_proj_bitmap), 0, input.data(),
                              input.size(), kBitOffset, count};
  cugeo_proj_bitmap output_bitmap{sizeof(cugeo_proj_bitmap), 0,
                               result.validity.data(), result.validity.size(),
                               kBitOffset, count};
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = contiguous(const_cast<double*>(rows.x.data()), count);
  io.y = contiguous(const_cast<double*>(rows.y.data()), count);
  io.out_x = contiguous(result.x.data(), count);
  io.out_y = contiguous(result.y.data(), count);
  io.input_validity = &input_bitmap;
  io.output_validity = &output_bitmap;
  io.status = contiguous_status(result.status.data(), count);
  check(cugeo_proj_transform_host(plan, &io, 0, 0, nullptr,  error), *error, "host oracle");
  return result;
}

void compare(const HostResult& reference, const std::vector<double>& got_x,
             const std::vector<double>& got_y,
             const std::vector<uint8_t>& got_status,
             const std::vector<uint8_t>& got_validity, bool inverse,
             uint32_t source, uint32_t target, const char* layout) {
  if (got_validity != reference.validity) {
    std::fprintf(stderr,
                 "%s validity bitmap mismatch EPSG:%u -> EPSG:%u\n", layout,
                 source, target);
    std::exit(2);
  }
  for (size_t i = 0; i < reference.x.size(); ++i) {
    if (got_status[i] != reference.status[i]) {
      std::fprintf(stderr,
                   "%s status mismatch EPSG:%u -> EPSG:%u row %zu: %u != %u\n",
                   layout, source, target, i, unsigned(got_status[i]),
                   unsigned(reference.status[i]));
      std::exit(3);
    }
    if (got_status[i] != CUGEO_PROJ_ROW_OK) {
      if (!std::isnan(got_x[i]) || !std::isnan(got_y[i])) {
        std::fprintf(stderr,
                     "%s failed row did not produce NaNs EPSG:%u -> EPSG:%u "
                     "row %zu\n",
                     layout, source, target, i);
        std::exit(4);
      }
      continue;
    }
    double error_metres;
    if (inverse) {
      const double longitude_delta =
          std::remainder(got_x[i] - reference.x[i], 360.0) *
          std::cos(reference.y[i] * kPi / 180.0);
      const double latitude_delta = got_y[i] - reference.y[i];
      error_metres =
          kA * std::hypot(longitude_delta * kPi / 180.0,
                          latitude_delta * kPi / 180.0);
    } else {
      error_metres =
          std::hypot(got_x[i] - reference.x[i], got_y[i] - reference.y[i]);
    }
    maximum_error_metres = std::max(maximum_error_metres, error_metres);
    if (error_metres > kToleranceMetres) {
      std::fprintf(stderr,
                   "%s numeric mismatch %.17g m EPSG:%u -> EPSG:%u row %zu\n",
                   layout, error_metres, source, target, i);
      std::exit(5);
    }
    if (!got_validity.empty() && !valid_at(got_validity, i)) {
      std::fprintf(stderr, "%s successful row marked null at row %zu\n", layout,
                   i);
      std::exit(6);
    }
  }
}

Rows forward_rows(uint32_t epsg) {
  const double limit = epsg == 3857   ? 85.0511287798066
                       : epsg == 3395 ? 89.0
                                      : 90.0;
  Rows rows{{0.0, 12.0, -77.0365, 179.5, 0.0,
             0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0,
             std::numeric_limits<double>::max()},
            {0.0, 45.0, 38.8977, -70.0, limit,
             std::nextafter(limit, std::numeric_limits<double>::infinity()),
             0.0, std::numeric_limits<double>::infinity(), 0.0, 0.0},
            {true, true, true, true, true, true, true, true, false, true}};
  rows.x.insert(rows.x.end(), {540.0, -540.0, 180.0, -180.0});
  rows.y.insert(rows.y.end(), 4, 0.0);
  rows.valid.insert(rows.valid.end(), 4, true);
  return rows;
}

double maximum_y(uint32_t epsg) {
  if (epsg == 3857) return kPi * kA;
  if (epsg == 4087) return kWgs84NormalizedMeridionalPole * kA;
  const double phi = 89.0 * kPi / 180.0;
  const double eccentricity = std::sqrt(kE2);
  return kA * (std::asinh(std::tan(phi)) -
               eccentricity * std::atanh(eccentricity * std::sin(phi)));
}

Rows inverse_rows(uint32_t epsg, cugeo_proj_error* error) {
  cugeo_proj_plan* forward = make_plan(4326, epsg, error);
  Rows seeds = forward_rows(epsg);
  seeds.x.resize(5);
  seeds.y.resize(5);
  seeds.valid.resize(5);
  HostResult projected = host_oracle(forward, seeds, error);
  cugeo_proj_plan_release(forward);

  const double maximum_x = kPi * kA;
  const double y_limit = maximum_y(epsg);
  Rows rows{projected.x, projected.y, std::vector<bool>(projected.x.size(), true)};
  rows.x.insert(rows.x.end(),
                {maximum_x, std::nextafter(maximum_x,
                                           std::numeric_limits<double>::infinity()),
                 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(),
                 std::numeric_limits<double>::infinity()});
  rows.y.insert(rows.y.end(),
                {0.0, 0.0, y_limit,
                 std::nextafter(y_limit,
                                std::numeric_limits<double>::infinity()),
                 0.0, 0.0});
  rows.valid.insert(rows.valid.end(), {true, true, true, true, true, false});
  return rows;
}

Rows general_tmerc_forward_rows(uint32_t epsg) {
  const double longitude_min = epsg == 7777 ? 92.15 : -62.09;
  const double longitude_max = epsg == 7777 ? 94.33 : -59.99;
  const double latitude_min = epsg == 7777 ? 6.7 : 9.83;
  const double latitude_max = epsg == 7777 ? 13.73 : 12.34;
  const double longitude_inside = epsg == 7777 ? 93.25 : -61.0;
  const double latitude_inside = epsg == 7777 ? 10.25 : 11.0;
  return Rows{{longitude_inside, longitude_min, longitude_max,
               std::nextafter(longitude_min,
                              -std::numeric_limits<double>::infinity()),
               std::numeric_limits<double>::quiet_NaN(), longitude_inside},
              {latitude_inside, latitude_min, latitude_max, latitude_inside,
               latitude_inside, latitude_inside},
              {true, true, true, true, true, false}};
}

Rows general_tmerc_inverse_rows(uint32_t epsg, cugeo_proj_error* error) {
  cugeo_proj_plan* forward = make_plan(4326, epsg, error);
  Rows seeds = general_tmerc_forward_rows(epsg);
  seeds.x.resize(3);
  seeds.y.resize(3);
  seeds.valid.resize(3);
  HostResult projected = host_oracle(forward, seeds, error);
  cugeo_proj_plan_release(forward);
  projected.x.push_back(std::numeric_limits<double>::quiet_NaN());
  projected.y.push_back(0.0);
  return Rows{projected.x, projected.y, {true, true, true, true}};
}

Rows project_seed_rows(uint32_t target, const Rows& seeds,
                       cugeo_proj_error* error) {
  cugeo_proj_plan* forward = make_plan(4326, target, error);
  HostResult projected = host_oracle(forward, seeds, error);
  cugeo_proj_plan_release(forward);
  return Rows{projected.x, projected.y,
              std::vector<bool>(projected.x.size(), true)};
}

void run_soa(cugeo_proj_prepared* prepared, cugeo_proj_workspace* workspace,
             cudaStream_t stream, const Rows& rows,
             const HostResult& reference, bool inverse, uint32_t source,
             uint32_t target, bool in_place, cugeo_proj_error* error) {
  const size_t count = rows.x.size();
  const size_t coordinate_bytes = count * sizeof(double);
  std::vector<uint8_t> input = input_validity(rows);
  std::vector<uint8_t> output(validity_bytes(count), 0xa5);
  std::vector<double> got_x(count), got_y(count);
  std::vector<uint8_t> got_status(count);

  double *device_x = nullptr, *device_y = nullptr;
  double *device_out_x = nullptr, *device_out_y = nullptr;
  uint8_t *device_input = nullptr, *device_output = nullptr,
          *device_status = nullptr;
  check_cuda(cudaMalloc(&device_x, coordinate_bytes), "cudaMalloc x");
  check_cuda(cudaMalloc(&device_y, coordinate_bytes), "cudaMalloc y");
  if (!in_place) {
    check_cuda(cudaMalloc(&device_out_x, coordinate_bytes), "cudaMalloc out x");
    check_cuda(cudaMalloc(&device_out_y, coordinate_bytes), "cudaMalloc out y");
  } else {
    device_out_x = device_x;
    device_out_y = device_y;
  }
  check_cuda(cudaMalloc(&device_input, input.size()), "cudaMalloc validity in");
  check_cuda(cudaMalloc(&device_output, output.size()), "cudaMalloc validity out");
  check_cuda(cudaMalloc(&device_status, count), "cudaMalloc status");
  check_cuda(cudaMemcpyAsync(device_x, rows.x.data(), coordinate_bytes,
                             cudaMemcpyHostToDevice, stream),
             "copy x");
  check_cuda(cudaMemcpyAsync(device_y, rows.y.data(), coordinate_bytes,
                             cudaMemcpyHostToDevice, stream),
             "copy y");
  check_cuda(cudaMemcpyAsync(device_input, input.data(), input.size(),
                             cudaMemcpyHostToDevice, stream),
             "copy input validity");
  check_cuda(cudaMemcpyAsync(device_output, output.data(), output.size(),
                             cudaMemcpyHostToDevice, stream),
             "copy output validity");

  cugeo_proj_bitmap input_bitmap{sizeof(cugeo_proj_bitmap), 0, device_input,
                              input.size(), kBitOffset, count};
  cugeo_proj_bitmap output_bitmap{sizeof(cugeo_proj_bitmap), 0, device_output,
                               output.size(), kBitOffset, count};
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = contiguous(device_x, count);
  io.y = contiguous(device_y, count);
  io.out_x = contiguous(device_out_x, count);
  io.out_y = contiguous(device_out_y, count);
  io.input_validity = &input_bitmap;
  io.output_validity = &output_bitmap;
  io.status = contiguous_status(device_status, count);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution, error),
        *error, in_place ? "enqueue in-place" : "enqueue SoA");
  check(cugeo_proj_execution_wait(execution, error), *error, "wait SoA");
  cugeo_proj_execution_release(execution);

  check_cuda(cudaMemcpy(got_x.data(), device_out_x, coordinate_bytes,
                        cudaMemcpyDeviceToHost),
             "read x");
  check_cuda(cudaMemcpy(got_y.data(), device_out_y, coordinate_bytes,
                        cudaMemcpyDeviceToHost),
             "read y");
  check_cuda(cudaMemcpy(got_status.data(), device_status, count,
                        cudaMemcpyDeviceToHost),
             "read status");
  check_cuda(cudaMemcpy(output.data(), device_output, output.size(),
                        cudaMemcpyDeviceToHost),
             "read validity");
  compare(reference, got_x, got_y, got_status, output, inverse, source, target,
          in_place ? "in-place" : "SoA");

  if (!in_place) {
    check_cuda(cudaFree(device_out_x), "cudaFree out x");
    check_cuda(cudaFree(device_out_y), "cudaFree out y");
  }
  check_cuda(cudaFree(device_x), "cudaFree x");
  check_cuda(cudaFree(device_y), "cudaFree y");
  check_cuda(cudaFree(device_input), "cudaFree validity in");
  check_cuda(cudaFree(device_output), "cudaFree validity out");
  check_cuda(cudaFree(device_status), "cudaFree status");
}

void run_strided_aos(cugeo_proj_prepared* prepared, cugeo_proj_workspace* workspace,
                     cudaStream_t stream, const Rows& rows,
                     const HostResult& reference, bool inverse,
                     uint32_t source, uint32_t target, cugeo_proj_error* error) {
  const size_t count = rows.x.size();
  std::vector<Pair> input_pairs(count), output_pairs(count);
  std::vector<StatusSlot> status_slots(count, StatusSlot{0, 0xcc});
  for (size_t i = 0; i < count; ++i) {
    input_pairs[i] = Pair{rows.x[i], rows.y[i], 1234567.0};
    output_pairs[i] = Pair{-999.0, -999.0, 7654321.0};
  }
  std::vector<uint8_t> input = input_validity(rows);
  std::vector<uint8_t> output(validity_bytes(count), 0xa5);
  Pair *device_input_pairs = nullptr, *device_output_pairs = nullptr;
  StatusSlot* device_status = nullptr;
  uint8_t *device_input = nullptr, *device_output = nullptr;
  check_cuda(cudaMalloc(&device_input_pairs, input_pairs.size() * sizeof(Pair)),
             "cudaMalloc AoS input");
  check_cuda(cudaMalloc(&device_output_pairs, output_pairs.size() * sizeof(Pair)),
             "cudaMalloc AoS output");
  check_cuda(cudaMalloc(&device_status, status_slots.size() * sizeof(StatusSlot)),
             "cudaMalloc strided status");
  check_cuda(cudaMalloc(&device_input, input.size()), "cudaMalloc AoS validity in");
  check_cuda(cudaMalloc(&device_output, output.size()),
             "cudaMalloc AoS validity out");
  check_cuda(cudaMemcpyAsync(device_input_pairs, input_pairs.data(),
                             input_pairs.size() * sizeof(Pair),
                             cudaMemcpyHostToDevice, stream),
             "copy AoS input");
  check_cuda(cudaMemcpyAsync(device_output_pairs, output_pairs.data(),
                             output_pairs.size() * sizeof(Pair),
                             cudaMemcpyHostToDevice, stream),
             "copy AoS output");
  check_cuda(cudaMemcpyAsync(device_status, status_slots.data(),
                             status_slots.size() * sizeof(StatusSlot),
                             cudaMemcpyHostToDevice, stream),
             "copy strided status");
  check_cuda(cudaMemcpyAsync(device_input, input.data(), input.size(),
                             cudaMemcpyHostToDevice, stream),
             "copy AoS validity in");
  check_cuda(cudaMemcpyAsync(device_output, output.data(), output.size(),
                             cudaMemcpyHostToDevice, stream),
             "copy AoS validity out");

  const size_t pair_extent = count * sizeof(Pair);
  cugeo_proj_bitmap input_bitmap{sizeof(cugeo_proj_bitmap), 0, device_input,
                              input.size(), kBitOffset, count};
  cugeo_proj_bitmap output_bitmap{sizeof(cugeo_proj_bitmap), 0, device_output,
                               output.size(), kBitOffset, count};
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = buffer(device_input_pairs, pair_extent, offsetof(Pair, x), sizeof(Pair),
                count);
  io.y = buffer(device_input_pairs, pair_extent, offsetof(Pair, y), sizeof(Pair),
                count);
  io.out_x = buffer(device_output_pairs, pair_extent, offsetof(Pair, x),
                    sizeof(Pair), count);
  io.out_y = buffer(device_output_pairs, pair_extent, offsetof(Pair, y),
                    sizeof(Pair), count);
  io.input_validity = &input_bitmap;
  io.output_validity = &output_bitmap;
  io.status = statuses(reinterpret_cast<uint8_t*>(device_status),
                       count * sizeof(StatusSlot), offsetof(StatusSlot, value),
                       sizeof(StatusSlot), count);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution, error),
        *error, "enqueue strided AoS");
  check(cugeo_proj_execution_wait(execution, error), *error, "wait strided AoS");
  cugeo_proj_execution_release(execution);

  check_cuda(cudaMemcpy(output_pairs.data(), device_output_pairs,
                        output_pairs.size() * sizeof(Pair),
                        cudaMemcpyDeviceToHost),
             "read AoS output");
  check_cuda(cudaMemcpy(status_slots.data(), device_status,
                        status_slots.size() * sizeof(StatusSlot),
                        cudaMemcpyDeviceToHost),
             "read strided status");
  check_cuda(cudaMemcpy(output.data(), device_output, output.size(),
                        cudaMemcpyDeviceToHost),
             "read AoS validity");
  std::vector<double> got_x(count), got_y(count);
  std::vector<uint8_t> got_status(count);
  for (size_t i = 0; i < count; ++i) {
    got_x[i] = output_pairs[i].x;
    got_y[i] = output_pairs[i].y;
    got_status[i] = status_slots[i].value;
    if (output_pairs[i].guard != 7654321.0 || status_slots[i].guard != 0xcc) {
      fail("strided AoS", "kernel modified padding bytes");
    }
  }
  compare(reference, got_x, got_y, got_status, output, inverse, source, target,
          "strided AoS");

  check_cuda(cudaFree(device_input_pairs), "cudaFree AoS input");
  check_cuda(cudaFree(device_output_pairs), "cudaFree AoS output");
  check_cuda(cudaFree(device_status), "cudaFree AoS status");
  check_cuda(cudaFree(device_input), "cudaFree AoS validity in");
  check_cuda(cudaFree(device_output), "cudaFree AoS validity out");
}

void run_profile(uint32_t source, uint32_t target, const Rows& rows,
                 CUcontext context, cudaStream_t stream, bool inverse) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* plan = make_plan(source, target, &error);
  HostResult reference = host_oracle(plan, rows, &error);
  cugeo_proj_prepared* prepared = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                             &prepared, &error),
        error, "prepare profile");
  cugeo_proj_workspace *workspace_a = nullptr, *workspace_b = nullptr;
  check(cugeo_proj_workspace_create_for_count(prepared, rows.x.size(), 0, 0, nullptr,
                                            &workspace_a, &error), error,
        "workspace A");
  check(cugeo_proj_workspace_create_for_count(prepared, rows.x.size(), 0, 0, nullptr,
                                            &workspace_b, &error), error,
        "workspace B");
  run_soa(prepared, workspace_a, stream, rows, reference, inverse, source, target,
          false, &error);
  run_soa(prepared, workspace_a, stream, rows, reference, inverse, source, target,
          true, &error);
  run_strided_aos(prepared, workspace_b, stream, rows, reference, inverse,
                  source, target, &error);
  cugeo_proj_workspace_release(workspace_a);
  cugeo_proj_workspace_release(workspace_b);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
}

void run_mercator_b_exact_contiguous(CUcontext context, cudaStream_t stream) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  Rows rows{
      {0.0,
       -180.0,
       180.0,
       std::nextafter(-180.0, -std::numeric_limits<double>::infinity()),
       std::nextafter(180.0, std::numeric_limits<double>::infinity()),
       100.0,
       100.0,
       std::numeric_limits<double>::quiet_NaN(),
       100.0,
       std::numeric_limits<double>::infinity()},
      {0.0,
       -89.0,
       89.0,
       0.0,
       0.0,
       -89.0,
       89.0,
       0.0,
       std::numeric_limits<double>::quiet_NaN(),
       0.0},
      std::vector<bool>(10, true)};
  rows.x.push_back(100.0);
  rows.y.push_back(
      std::nextafter(-89.0, -std::numeric_limits<double>::infinity()));
  rows.valid.push_back(true);
  rows.x.push_back(100.0);
  rows.y.push_back(
      std::nextafter(89.0, std::numeric_limits<double>::infinity()));
  rows.valid.push_back(true);

  cugeo_proj_plan* plan = make_plan(4326, 3994, &error);
  HostResult reference = host_oracle(plan, rows, &error);
  reference.validity.clear();
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                             &prepared, &error),
        error, "Mercator B exact prepare");
  check(cugeo_proj_workspace_create_for_count(prepared, rows.x.size(), 0, 0, nullptr,  &workspace,
                                            &error),
        error, "Mercator B exact workspace");

  const size_t count = rows.x.size();
  const size_t coordinate_bytes = count * sizeof(double);
  double *device_x = nullptr, *device_y = nullptr;
  double *device_out_x = nullptr, *device_out_y = nullptr;
  uint8_t* device_status = nullptr;
  check_cuda(cudaMalloc(&device_x, coordinate_bytes),
             "Mercator B exact malloc x");
  check_cuda(cudaMalloc(&device_y, coordinate_bytes),
             "Mercator B exact malloc y");
  check_cuda(cudaMalloc(&device_out_x, coordinate_bytes),
             "Mercator B exact malloc out x");
  check_cuda(cudaMalloc(&device_out_y, coordinate_bytes),
             "Mercator B exact malloc out y");
  check_cuda(cudaMalloc(&device_status, count),
             "Mercator B exact malloc status");

  std::vector<double> out_of_place_x(count), out_of_place_y(count);
  std::vector<double> in_place_x(count), in_place_y(count);
  std::vector<uint8_t> out_of_place_status(count), in_place_status(count);
  auto execute = [&](bool in_place, std::vector<double>& got_x,
                     std::vector<double>& got_y,
                     std::vector<uint8_t>& got_status) {
    check_cuda(cudaMemcpyAsync(device_x, rows.x.data(), coordinate_bytes,
                               cudaMemcpyHostToDevice, stream),
               "Mercator B exact copy x");
    check_cuda(cudaMemcpyAsync(device_y, rows.y.data(), coordinate_bytes,
                               cudaMemcpyHostToDevice, stream),
               "Mercator B exact copy y");
    cugeo_proj_transform_io io{};
    io.abi_size = sizeof(io);
    io.x = contiguous(device_x, count);
    io.y = contiguous(device_y, count);
    io.out_x = contiguous(in_place ? device_x : device_out_x, count);
    io.out_y = contiguous(in_place ? device_y : device_out_y, count);
    io.status = contiguous_status(device_status, count);
    cugeo_proj_execution* execution = nullptr;
    check(cugeo_proj_enqueue(prepared, workspace, &io,
                          reinterpret_cast<uintptr_t>(stream), &execution,
                          &error),
          error, in_place ? "Mercator B exact enqueue in-place"
                          : "Mercator B exact enqueue out-of-place");
    check(cugeo_proj_execution_wait(execution, &error), error,
          "Mercator B exact wait");
    cugeo_proj_execution_release(execution);
    check_cuda(cudaMemcpy(got_x.data(), in_place ? device_x : device_out_x,
                          coordinate_bytes, cudaMemcpyDeviceToHost),
               "Mercator B exact read x");
    check_cuda(cudaMemcpy(got_y.data(), in_place ? device_y : device_out_y,
                          coordinate_bytes, cudaMemcpyDeviceToHost),
               "Mercator B exact read y");
    check_cuda(cudaMemcpy(got_status.data(), device_status, count,
                          cudaMemcpyDeviceToHost),
               "Mercator B exact read status");
    std::vector<uint8_t> no_validity;
    compare(reference, got_x, got_y, got_status, no_validity, false, 4326, 3994,
            in_place ? "Mercator B exact in-place"
                     : "Mercator B exact out-of-place");
  };

  execute(false, out_of_place_x, out_of_place_y, out_of_place_status);
  execute(true, in_place_x, in_place_y, in_place_status);
  if (std::memcmp(out_of_place_x.data(), in_place_x.data(), coordinate_bytes) !=
          0 ||
      std::memcmp(out_of_place_y.data(), in_place_y.data(), coordinate_bytes) !=
          0 ||
      out_of_place_status != in_place_status) {
    fail("Mercator B exact in-place",
         "results differ bit-for-bit from out-of-place execution");
  }

  const size_t bitmap_bytes = ((count + 7) / 8 + 3) / 4 * 4;
  std::vector<uint8_t> validity(bitmap_bytes, 0xff);
  uint8_t *device_input_validity = nullptr, *device_output_validity = nullptr;
  check_cuda(cudaMalloc(&device_input_validity, bitmap_bytes),
             "Mercator B exact malloc input validity");
  check_cuda(cudaMalloc(&device_output_validity, bitmap_bytes),
             "Mercator B exact malloc output validity");
  check_cuda(cudaMemcpyAsync(device_input_validity, validity.data(),
                             bitmap_bytes, cudaMemcpyHostToDevice, stream),
             "Mercator B exact copy input validity");
  check_cuda(cudaMemcpyAsync(device_output_validity, validity.data(),
                             bitmap_bytes, cudaMemcpyHostToDevice, stream),
             "Mercator B exact copy output validity");
  check_cuda(cudaMemcpyAsync(device_x, rows.x.data(), coordinate_bytes,
                             cudaMemcpyHostToDevice, stream),
             "Mercator B exact descriptor copy x");
  check_cuda(cudaMemcpyAsync(device_y, rows.y.data(), coordinate_bytes,
                             cudaMemcpyHostToDevice, stream),
             "Mercator B exact descriptor copy y");
  cugeo_proj_bitmap input_bitmap{sizeof(cugeo_proj_bitmap), 0,
                              device_input_validity, bitmap_bytes, 0, count};
  cugeo_proj_bitmap output_bitmap{sizeof(cugeo_proj_bitmap), 0,
                               device_output_validity, bitmap_bytes, 0, count};
  cugeo_proj_transform_io descriptor_io{};
  descriptor_io.abi_size = sizeof(descriptor_io);
  descriptor_io.x = contiguous(device_x, count);
  descriptor_io.y = contiguous(device_y, count);
  descriptor_io.out_x = contiguous(device_out_x, count);
  descriptor_io.out_y = contiguous(device_out_y, count);
  descriptor_io.input_validity = &input_bitmap;
  descriptor_io.output_validity = &output_bitmap;
  descriptor_io.status = contiguous_status(device_status, count);
  cugeo_proj_execution* descriptor_execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &descriptor_io,
                        reinterpret_cast<uintptr_t>(stream),
                        &descriptor_execution, &error),
        error, "Mercator B exact descriptor enqueue");
  check(cugeo_proj_execution_wait(descriptor_execution, &error), error,
        "Mercator B exact descriptor wait");
  cugeo_proj_execution_release(descriptor_execution);
  std::vector<double> descriptor_x(count), descriptor_y(count);
  std::vector<uint8_t> descriptor_status(count);
  check_cuda(cudaMemcpy(descriptor_x.data(), device_out_x, coordinate_bytes,
                        cudaMemcpyDeviceToHost),
             "Mercator B exact descriptor read x");
  check_cuda(cudaMemcpy(descriptor_y.data(), device_out_y, coordinate_bytes,
                        cudaMemcpyDeviceToHost),
             "Mercator B exact descriptor read y");
  check_cuda(cudaMemcpy(descriptor_status.data(), device_status, count,
                        cudaMemcpyDeviceToHost),
             "Mercator B exact descriptor read status");
  if (std::memcmp(out_of_place_x.data(), descriptor_x.data(),
                  coordinate_bytes) != 0 ||
      std::memcmp(out_of_place_y.data(), descriptor_y.data(),
                  coordinate_bytes) != 0 ||
      out_of_place_status != descriptor_status) {
    fail("Mercator B exact descriptor",
         "results differ bit-for-bit from contiguous execution");
  }
  check_cuda(cudaFree(device_input_validity),
             "Mercator B exact free input validity");
  check_cuda(cudaFree(device_output_validity),
             "Mercator B exact free output validity");

  check_cuda(cudaFree(device_x), "Mercator B exact free x");
  check_cuda(cudaFree(device_y), "Mercator B exact free y");
  check_cuda(cudaFree(device_out_x), "Mercator B exact free out x");
  check_cuda(cudaFree(device_out_y), "Mercator B exact free out y");
  check_cuda(cudaFree(device_status), "Mercator B exact free status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
}

void run_zero_rows(uint32_t source, uint32_t target, CUcontext context,
                   cudaStream_t stream) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* plan = make_plan(source, target, &error);
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                             &prepared, &error),
        error, "zero prepare");
  check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr,  &workspace, &error), error,
        "zero workspace");
  double dummy = 0.0;
  uint8_t dummy_status = 0;
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = contiguous(&dummy, 0);
  io.y = contiguous(&dummy, 0);
  io.out_x = contiguous(&dummy, 0);
  io.out_y = contiguous(&dummy, 0);
  io.status = contiguous_status(&dummy_status, 0);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution, &error),
        error, "zero enqueue");
  check(cugeo_proj_execution_wait(execution, &error), error, "zero wait");
  cugeo_proj_execution_release(execution);
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
}

void run_concurrent_workspaces(uint32_t source, uint32_t target,
                               const Rows& rows, CUcontext context,
                               bool composed, const char* label) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* plan = make_plan(source, target, &error);
  HostResult reference = host_oracle(plan, rows, &error);
  const size_t count = rows.x.size();
  const size_t bytes = count * sizeof(double);
  cugeo_proj_prepared* prepared = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                             &prepared, &error),
        error, "concurrent prepare");
  cugeo_proj_workspace *workspace_a = nullptr, *workspace_b = nullptr;
  if (composed) {
    check(cugeo_proj_workspace_create_for_count(prepared, count, 0, 0, nullptr,  &workspace_a,
                                              &error),
          error, "concurrent composed workspace A");
    check(cugeo_proj_workspace_create_for_count(prepared, count, 0, 0, nullptr,  &workspace_b,
                                              &error),
          error, "concurrent composed workspace B");
  } else {
    check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr,  &workspace_a, &error), error,
          "concurrent workspace A");
    check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr,  &workspace_b, &error), error,
          "concurrent workspace B");
  }
  cudaStream_t stream_a = nullptr, stream_b = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream_a, cudaStreamNonBlocking),
             "create concurrent stream A");
  check_cuda(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking),
             "create concurrent stream B");

  double *device_x = nullptr, *device_y = nullptr;
  double *out_ax = nullptr, *out_ay = nullptr, *out_bx = nullptr,
         *out_by = nullptr;
  uint8_t *status_a = nullptr, *status_b = nullptr;
  check_cuda(cudaMalloc(&device_x, bytes), "concurrent malloc x");
  check_cuda(cudaMalloc(&device_y, bytes), "concurrent malloc y");
  check_cuda(cudaMalloc(&out_ax, bytes), "concurrent malloc ax");
  check_cuda(cudaMalloc(&out_ay, bytes), "concurrent malloc ay");
  check_cuda(cudaMalloc(&out_bx, bytes), "concurrent malloc bx");
  check_cuda(cudaMalloc(&out_by, bytes), "concurrent malloc by");
  check_cuda(cudaMalloc(&status_a, count), "concurrent malloc status A");
  check_cuda(cudaMalloc(&status_b, count), "concurrent malloc status B");
  check_cuda(cudaMemcpy(device_x, rows.x.data(), bytes, cudaMemcpyHostToDevice),
             "concurrent copy x");
  check_cuda(cudaMemcpy(device_y, rows.y.data(), bytes, cudaMemcpyHostToDevice),
             "concurrent copy y");
  complete_device_writes("complete concurrent input copies");
  cugeo_proj_transform_io io_a{};
  io_a.abi_size = sizeof(io_a);
  io_a.x = contiguous(device_x, count);
  io_a.y = contiguous(device_y, count);
  io_a.out_x = contiguous(out_ax, count);
  io_a.out_y = contiguous(out_ay, count);
  io_a.status = contiguous_status(status_a, count);
  cugeo_proj_transform_io io_b = io_a;
  io_b.out_x = contiguous(out_bx, count);
  io_b.out_y = contiguous(out_by, count);
  io_b.status = contiguous_status(status_b, count);
  cugeo_proj_execution *execution_a = nullptr, *execution_b = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace_a, &io_a,
                        reinterpret_cast<uintptr_t>(stream_a), &execution_a,
                        &error),
        error, "concurrent enqueue A");
  check(cugeo_proj_enqueue(prepared, workspace_b, &io_b,
                        reinterpret_cast<uintptr_t>(stream_b), &execution_b,
                        &error),
        error, "concurrent enqueue B");
  check(cugeo_proj_execution_wait(execution_a, &error), error,
        "concurrent wait A");
  check(cugeo_proj_execution_wait(execution_b, &error), error,
        "concurrent wait B");
  cugeo_proj_execution_release(execution_a);
  cugeo_proj_execution_release(execution_b);
  std::vector<double> got_ax(count), got_ay(count), got_bx(count), got_by(count);
  std::vector<uint8_t> got_status_a(count), got_status_b(count);
  check_cuda(cudaMemcpy(got_ax.data(), out_ax, bytes, cudaMemcpyDeviceToHost),
             "concurrent read ax");
  check_cuda(cudaMemcpy(got_ay.data(), out_ay, bytes, cudaMemcpyDeviceToHost),
             "concurrent read ay");
  check_cuda(cudaMemcpy(got_bx.data(), out_bx, bytes, cudaMemcpyDeviceToHost),
             "concurrent read bx");
  check_cuda(cudaMemcpy(got_by.data(), out_by, bytes, cudaMemcpyDeviceToHost),
             "concurrent read by");
  check_cuda(cudaMemcpy(got_status_a.data(), status_a, count,
                        cudaMemcpyDeviceToHost),
             "concurrent read status A");
  check_cuda(cudaMemcpy(got_status_b.data(), status_b, count,
                        cudaMemcpyDeviceToHost),
             "concurrent read status B");
  std::vector<uint8_t> no_validity;
  HostResult no_bitmap_reference = reference;
  no_bitmap_reference.validity.clear();
  compare(no_bitmap_reference, got_ax, got_ay, got_status_a, no_validity, false,
          source, target, label);
  compare(no_bitmap_reference, got_bx, got_by, got_status_b, no_validity, false,
          source, target, label);

  check_cuda(cudaFree(device_x), "concurrent free x");
  check_cuda(cudaFree(device_y), "concurrent free y");
  check_cuda(cudaFree(out_ax), "concurrent free ax");
  check_cuda(cudaFree(out_ay), "concurrent free ay");
  check_cuda(cudaFree(out_bx), "concurrent free bx");
  check_cuda(cudaFree(out_by), "concurrent free by");
  check_cuda(cudaFree(status_a), "concurrent free status A");
  check_cuda(cudaFree(status_b), "concurrent free status B");
  check_cuda(cudaStreamDestroy(stream_a), "destroy concurrent stream A");
  check_cuda(cudaStreamDestroy(stream_b), "destroy concurrent stream B");
  cugeo_proj_workspace_release(workspace_a);
  cugeo_proj_workspace_release(workspace_b);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
}

void run_graph_capture(CUcontext context, cudaStream_t stream) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* plan = make_crs_plan("epsg:32631", "EPSG:3857", &error);
  Rows rows{{500000.0, 611280.650891, 100000.0, NAN, 500000.0},
            {0.0, 110547.1057, 0.0, 0.0, 0.0},
            {true, true, true, true, true}};
  HostResult reference = host_oracle(plan, rows, &error);
  const size_t count = rows.x.size();
  const size_t bytes = count * sizeof(double);
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                             &prepared, &error),
        error, "graph prepare");
  size_t explain_size = 0;
  check(cugeo_proj_prepared_explain(prepared, nullptr, 0, &explain_size, &error),
        error, "composition prepared explain size");
  std::vector<char> explain(explain_size);
  check(cugeo_proj_prepared_explain(prepared, explain.data(), explain.size(),
                                 &explain_size, &error),
        error, "composition prepared explain");
  if (!std::strstr(explain.data(), "cuda-c-composed-fp64-v1") ||
      !std::strstr(explain.data(), "stage_sequence") ||
      !std::strstr(explain.data(), "4 * ceil(17 * maximum_rows / 4)")) {
    fail("composition prepared explain", "missing composed identity or scratch contract");
  }
  check(cugeo_proj_workspace_create_for_count(prepared, count, 0, 0, nullptr,  &workspace,
                                            &error), error,
        "graph workspace");
  double *device_x = nullptr, *device_y = nullptr, *device_out_x = nullptr,
         *device_out_y = nullptr;
  uint8_t* device_status = nullptr;
  check_cuda(cudaMalloc(&device_x, bytes), "graph malloc x");
  check_cuda(cudaMalloc(&device_y, bytes), "graph malloc y");
  check_cuda(cudaMalloc(&device_out_x, bytes), "graph malloc out x");
  check_cuda(cudaMalloc(&device_out_y, bytes), "graph malloc out y");
  check_cuda(cudaMalloc(&device_status, count), "graph malloc status");
  check_cuda(cudaMemcpy(device_x, rows.x.data(), bytes, cudaMemcpyHostToDevice),
             "graph copy x");
  check_cuda(cudaMemcpy(device_y, rows.y.data(), bytes, cudaMemcpyHostToDevice),
             "graph copy y");
  complete_device_writes("complete graph input copies");
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = contiguous(device_x, count);
  io.y = contiguous(device_y, count);
  io.out_x = contiguous(device_out_x, count);
  io.out_y = contiguous(device_out_y, count);
  io.status = contiguous_status(device_status, count);

  check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
             "begin graph capture");
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution, &error),
        error, "captured enqueue");
  cudaGraph_t graph = nullptr;
  check_cuda(cudaStreamEndCapture(stream, &graph), "end graph capture");
  cudaGraphExec_t graph_execution = nullptr;
  check_cuda(cudaGraphInstantiate(&graph_execution, graph, 0),
             "instantiate graph");
  check_cuda(cudaGraphLaunch(graph_execution, stream), "graph launch 1");
  check(cugeo_proj_execution_wait(execution, &error), error, "graph wait 1");
  check_cuda(cudaGraphLaunch(graph_execution, stream), "graph launch 2");
  check(cugeo_proj_execution_wait(execution, &error), error, "graph wait 2");

  std::vector<double> got_x(count), got_y(count);
  std::vector<uint8_t> got_status(count);
  check_cuda(cudaMemcpy(got_x.data(), device_out_x, bytes, cudaMemcpyDeviceToHost),
             "graph read x");
  check_cuda(cudaMemcpy(got_y.data(), device_out_y, bytes, cudaMemcpyDeviceToHost),
             "graph read y");
  check_cuda(cudaMemcpy(got_status.data(), device_status, count,
                        cudaMemcpyDeviceToHost),
             "graph read status");
  HostResult no_bitmap_reference = reference;
  no_bitmap_reference.validity.clear();
  std::vector<uint8_t> no_validity;
  compare(no_bitmap_reference, got_x, got_y, got_status, no_validity, false,
          32631, 3857, "composed graph replay");

  check_cuda(cudaGraphExecDestroy(graph_execution), "destroy graph execution");
  check_cuda(cudaGraphDestroy(graph), "destroy graph");
  cugeo_proj_execution_release(execution);
  check_cuda(cudaFree(device_x), "graph free x");
  check_cuda(cudaFree(device_y), "graph free y");
  check_cuda(cudaFree(device_out_x), "graph free out x");
  check_cuda(cudaFree(device_out_y), "graph free out y");
  check_cuda(cudaFree(device_status), "graph free status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
}

void run_second_context(CUdevice device, CUcontext primary) {
  CUcontext secondary = nullptr;
  check_driver(cuCtxCreate(&secondary, nullptr, CU_CTX_SCHED_AUTO, device),
               "create second context");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create second-context stream");
  run_profile(4326, 3857, forward_rows(3857), secondary, stream, false);
  run_profile(32631, 3857,
              Rows{{500000.0, 611280.650891}, {0.0, 110547.1057},
                   {true, true}},
              secondary, stream, false);
  check_cuda(cudaStreamDestroy(stream), "destroy second-context stream");
  check_driver(cuCtxDestroy(secondary), "destroy second context");
  check_driver(cuCtxSetCurrent(primary), "restore primary context");
}

void run_workspace_lifecycle(CUdevice device, CUcontext primary,
                             cudaStream_t stream) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* plan_a = make_plan(32631, 3857, &error);
  cugeo_proj_plan* plan_b = make_plan(3857, 32631, &error);
  cugeo_proj_prepared *prepared_a = nullptr, *prepared_b = nullptr;
  check(cugeo_proj_prepare_cuda(plan_a, reinterpret_cast<uintptr_t>(primary), nullptr, 0, 0, nullptr,
                             &prepared_a, &error),
        error, "lifecycle prepare A");
  check(cugeo_proj_prepare_cuda(plan_b, reinterpret_cast<uintptr_t>(primary), nullptr, 0, 0, nullptr,
                             &prepared_b, &error),
        error, "lifecycle prepare B");
  cugeo_proj_workspace *workspace_a = nullptr, *workspace_b = nullptr,
                     *workspace_zero = nullptr;
  check(cugeo_proj_workspace_create_for_count(prepared_a, 1, 0, 0, nullptr,  &workspace_a,
                                            &error),
        error, "lifecycle workspace A");
  check(cugeo_proj_workspace_create_for_count(prepared_b, 1, 0, 0, nullptr,  &workspace_b,
                                            &error),
        error, "lifecycle workspace B");
  check(cugeo_proj_workspace_create(prepared_a, 0, 0, nullptr,  &workspace_zero, &error), error,
        "lifecycle zero-capacity workspace");

  double *x = nullptr, *y = nullptr, *out_x = nullptr, *out_y = nullptr;
  uint8_t* status = nullptr;
  check_cuda(cudaMalloc(&x, sizeof(double)), "lifecycle malloc x");
  check_cuda(cudaMalloc(&y, sizeof(double)), "lifecycle malloc y");
  check_cuda(cudaMalloc(&out_x, sizeof(double)), "lifecycle malloc out x");
  check_cuda(cudaMalloc(&out_y, sizeof(double)), "lifecycle malloc out y");
  check_cuda(cudaMalloc(&status, 1), "lifecycle malloc status");
  double host_x = 500000.0, host_y = 0.0;
  check_cuda(cudaMemcpy(x, &host_x, sizeof(double), cudaMemcpyHostToDevice),
             "lifecycle copy x");
  check_cuda(cudaMemcpy(y, &host_y, sizeof(double), cudaMemcpyHostToDevice),
             "lifecycle copy y");
  complete_device_writes("complete lifecycle input copies");
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = contiguous(x, 1);
  io.y = contiguous(y, 1);
  io.out_x = contiguous(out_x, 1);
  io.out_y = contiguous(out_y, 1);
  io.status = contiguous_status(status, 1);

  cugeo_proj_execution* execution = nullptr;
  if (cugeo_proj_enqueue(prepared_a, workspace_zero, &io,
                      reinterpret_cast<uintptr_t>(stream), &execution,
                      &error) != CUGEO_PROJ_BUFFER_ERROR || execution) {
    fail("composed workspace requires row capacity", error.message);
  }
  if (cugeo_proj_enqueue(prepared_b, workspace_a, &io,
                      reinterpret_cast<uintptr_t>(stream), &execution,
                      &error) != CUGEO_PROJ_INVALID_ARGUMENT || execution) {
    fail("wrong prepared/workspace pairing", error.message);
  }

  check(cugeo_proj_enqueue(prepared_a, workspace_a, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution,
                        &error),
        error, "lifecycle enqueue");
  check(cugeo_proj_execution_wait(execution, &error), error, "lifecycle wait");
  int complete = 0;
  check(cugeo_proj_execution_query(execution, &complete, &error), error,
        "lifecycle query after wait");
  if (!complete) fail("lifecycle query", "waited execution was not complete");
  double got_x = 0.0, got_y = 0.0;
  uint8_t got_status = CUGEO_PROJ_ROW_NUMERICAL_FAILURE;
  check_cuda(cudaMemcpy(&got_x, out_x, sizeof(double), cudaMemcpyDeviceToHost),
             "lifecycle read out x");
  check_cuda(cudaMemcpy(&got_y, out_y, sizeof(double), cudaMemcpyDeviceToHost),
             "lifecycle read out y");
  check_cuda(cudaMemcpy(&got_status, status, 1, cudaMemcpyDeviceToHost),
             "lifecycle read status");
  if (got_status != CUGEO_PROJ_ROW_OK ||
      std::hypot(got_x - kA * 3.0 * kPi / 180.0, got_y) >
          kToleranceMetres) {
    fail("composed lifecycle result", "unexpected result or row status");
  }
  cugeo_proj_execution* rejected = nullptr;
  if (cugeo_proj_enqueue(prepared_a, workspace_a, &io,
                      reinterpret_cast<uintptr_t>(stream), &rejected,
                      &error) != CUGEO_PROJ_WORKSPACE_BUSY || rejected) {
    fail("busy until execution release", error.message);
  }
  cugeo_proj_execution_release(execution);
  execution = nullptr;
  check(cugeo_proj_enqueue(prepared_a, workspace_a, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution,
                        &error),
        error, "lifecycle reuse after release");
  cugeo_proj_execution_release(execution);

  CUcontext secondary = nullptr;
  check_driver(cuCtxCreate(&secondary, nullptr, CU_CTX_SCHED_AUTO, device),
               "lifecycle create secondary context");
  cugeo_proj_workspace* wrong_context = nullptr;
  if (cugeo_proj_workspace_create(prepared_a, 0, 0, nullptr,  &wrong_context, &error) ==
          CUGEO_PROJ_SUCCESS ||
      wrong_context) {
    fail("workspace wrong current context", error.message);
  }
  check_driver(cuCtxDestroy(secondary), "lifecycle destroy secondary context");
  check_driver(cuCtxSetCurrent(primary), "lifecycle restore primary context");

  check_cuda(cudaFree(x), "lifecycle free x");
  check_cuda(cudaFree(y), "lifecycle free y");
  check_cuda(cudaFree(out_x), "lifecycle free out x");
  check_cuda(cudaFree(out_y), "lifecycle free out y");
  check_cuda(cudaFree(status), "lifecycle free status");
  cugeo_proj_workspace_release(workspace_a);
  cugeo_proj_workspace_release(workspace_b);
  cugeo_proj_workspace_release(workspace_zero);
  cugeo_proj_prepared_release(prepared_a);
  cugeo_proj_prepared_release(prepared_b);
  cugeo_proj_plan_release(plan_a);
  cugeo_proj_plan_release(plan_b);
}

}  // namespace

int main() {
  if (cuInit(0) != CUDA_SUCCESS) {
    std::puts("UNTESTED: CUDA driver initialization failed");
    return 77;
  }
  int device_count = 0;
  if (cuDeviceGetCount(&device_count) != CUDA_SUCCESS || device_count == 0) {
    std::puts("UNTESTED: no CUDA device");
    return 77;
  }
  CUdevice device;
  CUcontext context;
  check_driver(cuDeviceGet(&device, 0), "get CUDA device");
  check_driver(cuDevicePrimaryCtxRetain(&context, device),
               "retain primary context");
  check_driver(cuCtxSetCurrent(context), "set primary context");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create non-default stream");

  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  for (uint32_t epsg : {3857u, 3395u, 4087u}) {
    if (requires_newer_proj(4326, epsg, context)) continue;
    run_profile(4326, epsg, forward_rows(epsg), context, stream, false);
    run_profile(epsg, 4326, inverse_rows(epsg, &error), context, stream, true);
    run_zero_rows(4326, epsg, context, stream);
    run_zero_rows(epsg, 4326, context, stream);
  }
  for (uint32_t epsg : {7777u, 8035u}) {
    run_profile(4326, epsg, general_tmerc_forward_rows(epsg), context, stream,
                false);
    run_profile(epsg, 4326, general_tmerc_inverse_rows(epsg, &error), context,
                stream, true);
  }
  run_mercator_b_exact_contiguous(context, stream);
  run_profile(
      32631, 3857,
      Rows{{500000.0, 611280.650891, 100000.0, NAN, 500000.0},
           {0.0, 110547.1057, 0.0, 0.0, 0.0},
           {true, true, true, true, false}},
      context, stream, false);
  run_profile(32631, 3857, Rows{{500000.0}, {0.0}, {true}}, context,
              nullptr, false);
  run_profile(
      3857, 32631,
      Rows{{kA * 3.0 * kPi / 180.0, kA * 20.0 * kPi / 180.0,
            std::nextafter(kPi * kA, std::numeric_limits<double>::infinity()),
            NAN, 0.0},
           {0.0, 0.0, 0.0, 0.0, 0.0},
           {true, true, true, true, false}},
      context, stream, false);
  Rows concurrent_direct = forward_rows(3857);
  concurrent_direct.x.resize(8);
  concurrent_direct.y.resize(8);
  concurrent_direct.valid.resize(8);
  run_concurrent_workspaces(4326, 3857, concurrent_direct, context, false,
                            "concurrent direct");
  run_concurrent_workspaces(
      32631, 3857,
      Rows{{500000.0, 611280.650891, 100000.0, NAN},
           {0.0, 110547.1057, 0.0, 0.0},
           {true, true, true, true}},
      context, true, "concurrent composed");
  if (!requires_newer_proj(3413, 6933, context))
    run_profile(
      3413, 6933,
      project_seed_rows(
          3413,
          Rows{{-45.0, -30.0, 0.0, 45.0},
               {65.0, 70.0, 80.0, 85.0},
               {true, true, true, true}},
          &error),
      context, stream, false);
  run_graph_capture(context, stream);
  run_workspace_lifecycle(device, context, stream);
  run_second_context(device, context);

  check_cuda(cudaStreamDestroy(stream), "destroy non-default stream");
  check_driver(cuDevicePrimaryCtxRelease(device), "release primary context");
  std::printf(
      "PASS: CUDA cylindrical profiles/directions, in-place, strided AoS, "
      "nullable/status semantics, streams, direct and composed concurrent "
      "workspaces, graph replay, later-family composition, zero rows, "
      "composed lifecycle, and second context; maximum error %.17g m\n",
      maximum_error_metres);
  if (untested_pairs)
    std::printf("UNTESTED: %zu cylindrical pairs require a newer runtime PROJ\n",
                untested_pairs);
  return 0;
}
