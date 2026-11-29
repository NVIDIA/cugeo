// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// World and pseudocylindrical regressions: Eckert IV inverse convergence,
// Robinson knots and Mollweide dispatch and polar rows.
#include "support/projection_surface.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace cugeo_proj_test;

void run_eckert4_inverse_convergence_regression(CUcontext context,
                                                cudaStream_t stream) {
  constexpr std::array<double, 9> kTransitionLatitudes = {
      87.58, 87.94817, 88.225, 88.231, 88.23832681844384, 88.23906,
      88.23907, 88.239073, 88.2391};
  constexpr size_t kCount =
      1 + kTransitionLatitudes.size() * 3 * 2 * 2;
  const Profile profile{
      "world", "eckert-iv-inverse-convergence-regression", kSphere,
      "+proj=eck4 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
      {0, 0, 0, 0, 0, 0}, false};
  const FailureScope scope(profile_label(profile));
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* forward = make_plan(profile, false, &error);
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);

  std::array<double, kCount> seed_longitude{}, seed_latitude{}, input_x{},
      input_y{}, got_longitude{}, got_latitude{}, roundtrip_x{}, roundtrip_y{};
  std::array<uint8_t, kCount> forward_status{}, inverse_status{},
      roundtrip_status{};
  input_x[0] = 8'338'215.515088013;
  input_y[0] = -8'444'199.716647502;
  size_t row = 1;
  for (double magnitude : kTransitionLatitudes) {
    const std::array<double, 3> adjacent = {
        std::nextafter(magnitude, 0.0), magnitude,
        std::nextafter(magnitude, std::numeric_limits<double>::infinity())};
    for (double latitude : adjacent) {
      for (double sign : {-1.0, 1.0}) {
        for (double longitude : {-179.999, 179.999}) {
          seed_longitude[row] = longitude;
          seed_latitude[row] = std::copysign(latitude, sign);
          ++row;
        }
      }
    }
  }
  if (row != kCount)
    fail("Eckert IV convergence regression",
         "incorrect convergence fixture count");

  cugeo_proj_transform_io host_io{};
  host_io.abi_size = sizeof(host_io);
  host_io.x = contiguous(seed_longitude.data() + 1, kCount - 1);
  host_io.y = contiguous(seed_latitude.data() + 1, kCount - 1);
  host_io.out_x = contiguous(input_x.data() + 1, kCount - 1);
  host_io.out_y = contiguous(input_y.data() + 1, kCount - 1);
  host_io.status = contiguous_status(forward_status.data() + 1, kCount - 1);
  check(cugeo_proj_transform_host(forward, &host_io, 0, 0, nullptr,  &error), error,
        "Eckert IV convergence seed oracle");
  for (row = 1; row < kCount; ++row) {
    if (forward_status[row] != CUGEO_PROJ_ROW_OK)
      fail("Eckert IV convergence regression",
           "PROJ rejected a convergence seed");
  }

  const size_t bytes = kCount * sizeof(double);
  double *device_x = nullptr, *device_y = nullptr;
  double *device_longitude = nullptr, *device_latitude = nullptr;
  uint8_t* device_status = nullptr;
  check_cuda(cudaMalloc(&device_x, bytes),
             "cudaMalloc Eckert IV fixture x");
  check_cuda(cudaMalloc(&device_y, bytes),
             "cudaMalloc Eckert IV fixture y");
  check_cuda(cudaMalloc(&device_longitude, bytes),
             "cudaMalloc Eckert IV fixture longitude");
  check_cuda(cudaMalloc(&device_latitude, bytes),
             "cudaMalloc Eckert IV fixture latitude");
  check_cuda(cudaMalloc(&device_status, kCount),
             "cudaMalloc Eckert IV fixture status");
  check_cuda(cudaMemcpyAsync(device_x, input_x.data(), bytes,
                             cudaMemcpyHostToDevice, stream),
             "copy Eckert IV fixture x");
  check_cuda(cudaMemcpyAsync(device_y, input_y.data(), bytes,
                             cudaMemcpyHostToDevice, stream),
             "copy Eckert IV fixture y");

  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, &error),
        error, "prepare Eckert IV convergence regression");
  check(cugeo_proj_workspace_create_for_count(prepared, kCount, 0, 0, nullptr,  &workspace, &error),
        error, "create Eckert IV convergence workspace");
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = contiguous(device_x, kCount);
  io.y = contiguous(device_y, kCount);
  io.out_x = contiguous(device_longitude, kCount);
  io.out_y = contiguous(device_latitude, kCount);
  io.status = contiguous_status(device_status, kCount);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution,
                        &error),
        error, "enqueue Eckert IV convergence regression");
  check(cugeo_proj_execution_wait(execution, &error), error,
        "wait Eckert IV convergence regression");
  cugeo_proj_execution_release(execution);
  check_cuda(cudaMemcpy(got_longitude.data(), device_longitude, bytes,
                        cudaMemcpyDeviceToHost),
             "read Eckert IV fixture longitude");
  check_cuda(cudaMemcpy(got_latitude.data(), device_latitude, bytes,
                        cudaMemcpyDeviceToHost),
             "read Eckert IV fixture latitude");
  check_cuda(cudaMemcpy(inverse_status.data(), device_status, kCount,
                        cudaMemcpyDeviceToHost),
             "read Eckert IV fixture status");

  host_io.x = contiguous(got_longitude.data(), kCount);
  host_io.y = contiguous(got_latitude.data(), kCount);
  host_io.out_x = contiguous(roundtrip_x.data(), kCount);
  host_io.out_y = contiguous(roundtrip_y.data(), kCount);
  host_io.status = contiguous_status(roundtrip_status.data(), kCount);
  check(cugeo_proj_transform_host(forward, &host_io, 0, 0, nullptr,  &error), error,
        "Eckert IV inverse forward-residual oracle");
  for (row = 0; row < kCount; ++row) {
    if (inverse_status[row] != CUGEO_PROJ_ROW_OK ||
        roundtrip_status[row] != CUGEO_PROJ_ROW_OK)
      fail("Eckert IV convergence regression",
           "CUDA inverse or PROJ re-forward rejected a fixture");
    const double residual =
        std::hypot(roundtrip_x[row] - input_x[row],
                   roundtrip_y[row] - input_y[row]);
    if (!(residual <= kToleranceMetres)) {
      std::fprintf(stderr,
                   "world/%s Eckert IV convergence row %zu residual %.17g "
                   "metres; input (%.17g, %.17g), inverse (%.17g, %.17g)\n",
                   profile.name, row, residual, input_x[row], input_y[row],
                   got_longitude[row], got_latitude[row]);
      std::exit(2);
    }
  }

  check_cuda(cudaFree(device_x), "cudaFree Eckert IV fixture x");
  check_cuda(cudaFree(device_y), "cudaFree Eckert IV fixture y");
  check_cuda(cudaFree(device_longitude),
             "cudaFree Eckert IV fixture longitude");
  check_cuda(cudaFree(device_latitude),
             "cudaFree Eckert IV fixture latitude");
  check_cuda(cudaFree(device_status),
             "cudaFree Eckert IV fixture status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(inverse);
  cugeo_proj_plan_release(forward);
}


void run_robinson_knot_regression(CUcontext context, cudaStream_t stream) {
  constexpr double kAuthalicRadius = 6371007.180918474;
  constexpr double kRobinsonFy = 1.3523;
  constexpr uint32_t kYBits[] = {
      0x3d7df3b6u, 0x3dfdf3b6u, 0x3e3e76c9u, 0x3e7df3b6u,
      0x3e9eb852u, 0x3ebe76c9u, 0x3ede353fu, 0x3efdd97fu,
      0x3f0e9e1bu, 0x3f1e1b09u, 0x3f2d4952u, 0x3f3c0ebfu,
      0x3f4a511au, 0x3f57ef9eu, 0x3f64c2f8u, 0x3f707c85u,
      0x3f79e1b1u, 0x3f800000u,
  };
  constexpr size_t kRowsPerKnot = 10;
  constexpr size_t kCount =
      sizeof(kYBits) / sizeof(kYBits[0]) * kRowsPerKnot;
  const Profile profile{
      "sinu-robin", "robinson-knot-regression", kSphere,
      "+proj=robin +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
      {0, 0, 0, 0, 0, 0}, false};
  const FailureScope scope(profile_label(profile));
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);

  std::array<double, kCount> input_x{}, input_y{}, expected_x{}, expected_y{},
      got_x{}, got_y{};
  std::array<uint8_t, kCount> expected_status{}, got_status{};
  for (size_t knot_index = 0;
       knot_index < sizeof(kYBits) / sizeof(kYBits[0]); ++knot_index) {
    float coefficient;
    std::memcpy(&coefficient, &kYBits[knot_index], sizeof(coefficient));
    const double knot = static_cast<double>(coefficient);
    for (size_t sign_index = 0; sign_index < 2; ++sign_index) {
      const double boundary = std::copysign(
          (kAuthalicRadius * kRobinsonFy) * knot,
          sign_index == 0 ? 1.0 : -1.0);
      double material_below = boundary;
      double material_above = boundary;
      for (int adjacent = 0; adjacent < 64; ++adjacent) {
        material_below = std::nextafter(
            material_below, -std::numeric_limits<double>::infinity());
        material_above = std::nextafter(
            material_above, std::numeric_limits<double>::infinity());
      }
      const size_t base =
          knot_index * kRowsPerKnot + sign_index * (kRowsPerKnot / 2);
      input_y[base] = std::nextafter(
          boundary, -std::numeric_limits<double>::infinity());
      input_y[base + 1] = boundary;
      input_y[base + 2] = std::nextafter(
          boundary, std::numeric_limits<double>::infinity());
      input_y[base + 3] = material_below;
      input_y[base + 4] = material_above;

      const double below_target =
          std::fabs((material_below / kAuthalicRadius) / kRobinsonFy);
      const double above_target =
          std::fabs((material_above / kAuthalicRadius) / kRobinsonFy);
      const double snap_tolerance =
          8.0 * std::numeric_limits<double>::epsilon() * std::fabs(knot);
      if (!(std::fabs(knot - below_target) > snap_tolerance &&
            std::fabs(above_target - knot) > snap_tolerance)) {
        fail("Robinson knot regression",
             "material side controls did not clear the kernel snap envelope");
      }
    }
  }

  cugeo_proj_transform_io host_io{};
  host_io.abi_size = sizeof(host_io);
  host_io.x = contiguous(input_x.data(), kCount);
  host_io.y = contiguous(input_y.data(), kCount);
  host_io.out_x = contiguous(expected_x.data(), kCount);
  host_io.out_y = contiguous(expected_y.data(), kCount);
  host_io.status = contiguous_status(expected_status.data(), kCount);
  check(cugeo_proj_transform_host(inverse, &host_io, 0, 0, nullptr,  &error), error,
        "Robinson knot host oracle");

  double *device_x = nullptr, *device_y = nullptr;
  double *device_out_x = nullptr, *device_out_y = nullptr;
  uint8_t* device_status = nullptr;
  const size_t bytes = kCount * sizeof(double);
  check_cuda(cudaMalloc(&device_x, bytes), "cudaMalloc knot x");
  check_cuda(cudaMalloc(&device_y, bytes), "cudaMalloc knot y");
  check_cuda(cudaMalloc(&device_out_x, bytes),
             "cudaMalloc knot out x");
  check_cuda(cudaMalloc(&device_out_y, bytes),
             "cudaMalloc knot out y");
  check_cuda(cudaMalloc(&device_status, kCount),
             "cudaMalloc knot status");
  check_cuda(cudaMemcpyAsync(device_x, input_x.data(), bytes,
                             cudaMemcpyHostToDevice, stream),
             "copy knot x");
  check_cuda(cudaMemcpyAsync(device_y, input_y.data(), bytes,
                             cudaMemcpyHostToDevice, stream),
             "copy knot y");
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, &error),
        error, "prepare Robinson knot regression");
  check(cugeo_proj_workspace_create_for_count(prepared, kCount, 0, 0, nullptr,  &workspace,
                                                     &error),
        error, "create Robinson knot workspace");
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = contiguous(device_x, kCount);
  io.y = contiguous(device_y, kCount);
  io.out_x = contiguous(device_out_x, kCount);
  io.out_y = contiguous(device_out_y, kCount);
  io.status = contiguous_status(device_status, kCount);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution,
                        &error),
        error, "enqueue Robinson knot regression");
  check(cugeo_proj_execution_wait(execution, &error), error,
        "wait Robinson knot regression");
  cugeo_proj_execution_release(execution);
  check_cuda(cudaMemcpy(got_x.data(), device_out_x, bytes,
                        cudaMemcpyDeviceToHost),
             "read knot longitude");
  check_cuda(cudaMemcpy(got_y.data(), device_out_y, bytes,
                        cudaMemcpyDeviceToHost),
             "read knot latitude");
  check_cuda(cudaMemcpy(got_status.data(), device_status, kCount,
                        cudaMemcpyDeviceToHost),
             "read knot status");
  for (size_t row = 0; row < kCount; ++row) {
    if (got_status[row] != expected_status[row])
      fail("Robinson knot regression", "status differs from PROJ");
    if (got_status[row] == CUGEO_PROJ_ROW_OK &&
        error_metres(got_x[row], got_y[row], expected_x[row], expected_y[row],
                     true) > kToleranceMetres)
      fail("Robinson knot regression",
           "knot or one-sided interval result differs from PROJ");
  }

  check_cuda(cudaFree(device_x), "cudaFree knot x");
  check_cuda(cudaFree(device_y), "cudaFree knot y");
  check_cuda(cudaFree(device_out_x), "cudaFree knot out x");
  check_cuda(cudaFree(device_out_y), "cudaFree knot out y");
  check_cuda(cudaFree(device_status), "cudaFree knot status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(inverse);
}


void run_mollweide_small_inverse_dispatch_regression(
    const Profile& profile, CUcontext context, cudaStream_t stream) {
  if (std::strcmp(profile.name, "mollweide") != 0) return;
  if (!runtime_supports(profile, context)) return;

  constexpr size_t kMaximumCount = 33;
  constexpr size_t kOffsetElements = 1;
  constexpr size_t kStorageCount = kMaximumCount + 2;
  constexpr size_t kCounts[] = {32, 33};
  constexpr double kRadius = 6371007.180918474;
  constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
  constexpr double kInputGuard = -8.7654321e99;
  constexpr double kOutputGuard = 9.8765432e99;
  constexpr uint8_t kStatusGuard = 0xa7;

  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* forward = make_plan(profile, false, &error);
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);

  std::array<double, kMaximumCount> longitude{}, latitude{}, input_x{},
      input_y{}, expected_x{}, expected_y{};
  std::array<uint8_t, kMaximumCount> forward_status{}, expected_status{};
  for (size_t row = 0; row < kMaximumCount; ++row) {
    longitude[row] = -150.0 + 10.0 * static_cast<double>(row % 31);
    latitude[row] = -70.0 + 10.0 * static_cast<double>(row % 15);
  }
  cugeo_proj_transform_io host_forward{};
  host_forward.abi_size = sizeof(host_forward);
  host_forward.x = contiguous(longitude.data(), kMaximumCount);
  host_forward.y = contiguous(latitude.data(), kMaximumCount);
  host_forward.out_x = contiguous(input_x.data(), kMaximumCount);
  host_forward.out_y = contiguous(input_y.data(), kMaximumCount);
  host_forward.status =
      contiguous_status(forward_status.data(), kMaximumCount);
  check(cugeo_proj_transform_host(forward, &host_forward, 0, 0, nullptr,  &error), error,
        "Mollweide small-dispatch forward oracle");
  for (uint8_t status : forward_status) {
    if (status != CUGEO_PROJ_ROW_OK)
      fail("Mollweide small-dispatch forward oracle",
           "interior seed was rejected");
  }

  const double x_limit = 2.0 * kSqrt2 * kRadius;
  const double y_limit = kSqrt2 * kRadius;
  input_x[0] = -0.0;
  input_y[0] = +0.0;
  input_x[1] = std::numeric_limits<double>::quiet_NaN();
  input_y[1] = 0.0;
  input_x[2] = 0.0;
  input_y[2] = std::numeric_limits<double>::infinity();
  input_x[3] = std::nextafter(x_limit,
                              std::numeric_limits<double>::infinity());
  input_y[3] = 0.0;
  input_x[4] = 0.0;
  input_y[4] = std::nextafter(y_limit,
                              std::numeric_limits<double>::infinity());
  // Rounded projected coordinates in the cancellation-sensitive polar lane.
  input_x[5] = 0.3069167933559421;
  input_y[5] = 9009964.761231283;
  input_x[6] = -input_x[5];
  input_y[6] = -input_y[5];
  // Inside the rectangular bounds but outside the curved Mollweide outline.
  input_x[7] = 0.9 * x_limit;
  input_y[7] = 0.9 * y_limit;

  cugeo_proj_transform_io host_inverse{};
  host_inverse.abi_size = sizeof(host_inverse);
  host_inverse.x = contiguous(input_x.data(), kMaximumCount);
  host_inverse.y = contiguous(input_y.data(), kMaximumCount);
  host_inverse.out_x = contiguous(expected_x.data(), kMaximumCount);
  host_inverse.out_y = contiguous(expected_y.data(), kMaximumCount);
  host_inverse.status =
      contiguous_status(expected_status.data(), kMaximumCount);
  check(cugeo_proj_transform_host(inverse, &host_inverse, 0, 0, nullptr,  &error), error,
        "Mollweide small-dispatch inverse oracle");
  if (expected_status[0] != CUGEO_PROJ_ROW_OK ||
      expected_status[1] != CUGEO_PROJ_ROW_INVALID_INPUT ||
      expected_status[2] != CUGEO_PROJ_ROW_INVALID_INPUT ||
      expected_status[3] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
      expected_status[4] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN) {
    fail("Mollweide small-dispatch inverse oracle",
         "hard-row status classification changed");
  }
  // PROJ reports numerical failure for the two rounded polar coordinates and
  // for the point outside the curved outline. Classify these three rows from
  // the analytic Mollweide outline instead: rows 5 and 6 are strict interior
  // points, while row 7 has normalized ellipse sum 0.9^2 + 0.9^2 > 1.
  expected_status[5] = CUGEO_PROJ_ROW_OK;
  expected_status[6] = CUGEO_PROJ_ROW_OK;
  expected_status[7] = CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
  // Use the independently derived polar values already exercised by
  // run_mollweide_polar_cancellation_regression.
  expected_x[5] = 157.66984154345593;
  expected_y[5] = 89.99999999985687;
  expected_x[6] = -expected_x[5];
  expected_y[6] = -expected_y[5];

  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, &error),
        error, "prepare Mollweide small-dispatch inverse");
  check(cugeo_proj_workspace_create_for_count(prepared, kMaximumCount, 0, 0, nullptr,  &workspace,
                                           &error),
        error, "create Mollweide small-dispatch workspace");

  double *device_input_x = nullptr, *device_input_y = nullptr;
  double *device_output_x = nullptr, *device_output_y = nullptr;
  uint8_t* device_status = nullptr;
  constexpr size_t kStorageBytes = kStorageCount * sizeof(double);
  check_cuda(cudaMalloc(&device_input_x, kStorageBytes),
             "cudaMalloc Mollweide small input x");
  check_cuda(cudaMalloc(&device_input_y, kStorageBytes),
             "cudaMalloc Mollweide small input y");
  check_cuda(cudaMalloc(&device_output_x, kStorageBytes),
             "cudaMalloc Mollweide small output x");
  check_cuda(cudaMalloc(&device_output_y, kStorageBytes),
             "cudaMalloc Mollweide small output y");
  check_cuda(cudaMalloc(&device_status, kStorageCount),
             "cudaMalloc Mollweide small status");

  std::array<std::array<double, kMaximumCount>, 2> cutoff_x{}, cutoff_y{};
  std::array<std::array<uint8_t, kMaximumCount>, 2> cutoff_status{};
  for (size_t count_index = 0; count_index < 2; ++count_index) {
    const size_t count = kCounts[count_index];
    // 32 satisfies the exact-kernel dispatch predicate. 33 is the first count
    // that necessarily uses the generic contiguous fallback.
    for (bool in_place : {false, true}) {
      std::array<double, kStorageCount> host_input_x{}, host_input_y{},
          host_output_x{}, host_output_y{};
      std::array<uint8_t, kStorageCount> host_status{};
      host_input_x.fill(kInputGuard);
      host_input_y.fill(kInputGuard);
      host_output_x.fill(kOutputGuard);
      host_output_y.fill(kOutputGuard);
      host_status.fill(kStatusGuard);
      for (size_t row = 0; row < count; ++row) {
        host_input_x[kOffsetElements + row] = input_x[row];
        host_input_y[kOffsetElements + row] = input_y[row];
      }
      check_cuda(cudaMemcpyAsync(device_input_x, host_input_x.data(),
                                 kStorageBytes, cudaMemcpyHostToDevice, stream),
                 "copy Mollweide small input x");
      check_cuda(cudaMemcpyAsync(device_input_y, host_input_y.data(),
                                 kStorageBytes, cudaMemcpyHostToDevice, stream),
                 "copy Mollweide small input y");
      check_cuda(cudaMemcpyAsync(device_output_x, host_output_x.data(),
                                 kStorageBytes, cudaMemcpyHostToDevice, stream),
                 "initialize Mollweide small output x");
      check_cuda(cudaMemcpyAsync(device_output_y, host_output_y.data(),
                                 kStorageBytes, cudaMemcpyHostToDevice, stream),
                 "initialize Mollweide small output y");
      check_cuda(cudaMemcpyAsync(device_status, host_status.data(),
                                 kStorageCount, cudaMemcpyHostToDevice, stream),
                 "initialize Mollweide small status");

      cugeo_proj_transform_io io{};
      io.abi_size = sizeof(io);
      io.x = buffer(device_input_x, kStorageBytes,
                    kOffsetElements * sizeof(double), sizeof(double), count);
      io.y = buffer(device_input_y, kStorageBytes,
                    kOffsetElements * sizeof(double), sizeof(double), count);
      io.out_x = buffer(in_place ? device_input_x : device_output_x,
                        kStorageBytes, kOffsetElements * sizeof(double),
                        sizeof(double), count);
      io.out_y = buffer(in_place ? device_input_y : device_output_y,
                        kStorageBytes, kOffsetElements * sizeof(double),
                        sizeof(double), count);
      io.status = statuses(device_status, kStorageCount, kOffsetElements, 1,
                           count);
      cugeo_proj_execution* execution = nullptr;
      check(cugeo_proj_enqueue(prepared, workspace, &io,
                            reinterpret_cast<uintptr_t>(stream), &execution,
                            &error),
            error, in_place ? "enqueue Mollweide small in-place"
                            : "enqueue Mollweide small out-of-place");
      check(cugeo_proj_execution_wait(execution, &error), error,
            "wait Mollweide small-dispatch inverse");
      cugeo_proj_execution_release(execution);

      double* result_x = in_place ? device_input_x : device_output_x;
      double* result_y = in_place ? device_input_y : device_output_y;
      check_cuda(cudaMemcpy(host_output_x.data(), result_x, kStorageBytes,
                            cudaMemcpyDeviceToHost),
                 "read Mollweide small output x");
      check_cuda(cudaMemcpy(host_output_y.data(), result_y, kStorageBytes,
                            cudaMemcpyDeviceToHost),
                 "read Mollweide small output y");
      check_cuda(cudaMemcpy(host_status.data(), device_status, kStorageCount,
                            cudaMemcpyDeviceToHost),
                 "read Mollweide small status");

      if (host_output_x.front() != (in_place ? kInputGuard : kOutputGuard) ||
          host_output_y.front() != (in_place ? kInputGuard : kOutputGuard) ||
          host_output_x[kOffsetElements + count] !=
              (in_place ? kInputGuard : kOutputGuard) ||
          host_output_y[kOffsetElements + count] !=
              (in_place ? kInputGuard : kOutputGuard) ||
          host_status.front() != kStatusGuard ||
          host_status[kOffsetElements + count] != kStatusGuard) {
        fail("Mollweide small-dispatch inverse",
             "nonzero-offset guard was modified");
      }
      for (size_t row = 0; row < count; ++row) {
        const size_t storage_row = kOffsetElements + row;
        if (host_status[storage_row] != expected_status[row])
          fail("Mollweide small-dispatch inverse",
               "CUDA status differs from the independent oracle");
        if (!in_place) cutoff_status[count_index][row] = host_status[storage_row];
        if (expected_status[row] != CUGEO_PROJ_ROW_OK) {
          if (!std::isnan(host_output_x[storage_row]) ||
              !std::isnan(host_output_y[storage_row]))
            fail("Mollweide small-dispatch inverse",
                 "failed row did not produce two NaNs");
          continue;
        }
        if (error_metres(host_output_x[storage_row],
                         host_output_y[storage_row], expected_x[row],
                         expected_y[row], true) > kToleranceMetres)
          fail("Mollweide small-dispatch inverse",
               "CUDA result differs from the independent oracle");
        if (!in_place) {
          cutoff_x[count_index][row] = host_output_x[storage_row];
          cutoff_y[count_index][row] = host_output_y[storage_row];
        } else if (host_output_x[storage_row] != cutoff_x[count_index][row] ||
                   host_output_y[storage_row] != cutoff_y[count_index][row] ||
                   host_status[storage_row] !=
                       cutoff_status[count_index][row]) {
          fail("Mollweide small-dispatch inverse",
               "exact in-place result differs from out-of-place result");
        }
      }
    }
  }
  for (size_t row = 0; row < kCounts[0]; ++row) {
    if (cutoff_status[0][row] != cutoff_status[1][row])
      fail("Mollweide small-dispatch cutoff",
           "32-row exact path and 33-row fallback statuses differ");
    if (cutoff_status[0][row] == CUGEO_PROJ_ROW_OK &&
        error_metres(cutoff_x[0][row], cutoff_y[0][row], cutoff_x[1][row],
                     cutoff_y[1][row], true) > kToleranceMetres)
      fail("Mollweide small-dispatch cutoff",
           "32-row exact path and 33-row fallback results differ");
  }

  check_cuda(cudaFree(device_input_x),
             "cudaFree Mollweide small input x");
  check_cuda(cudaFree(device_input_y),
             "cudaFree Mollweide small input y");
  check_cuda(cudaFree(device_output_x),
             "cudaFree Mollweide small output x");
  check_cuda(cudaFree(device_output_y),
             "cudaFree Mollweide small output y");
  check_cuda(cudaFree(device_status),
             "cudaFree Mollweide small status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(inverse);
  cugeo_proj_plan_release(forward);
}


void run_mollweide_polar_cancellation_regression(const Profile& profile,
                                                  CUcontext context,
                                                  cudaStream_t stream) {
  if (std::strcmp(profile.name, "mollweide") != 0) return;
  if (!runtime_supports(profile, context)) return;

  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* forward = make_plan(profile, false, &error);
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);
  cugeo_proj_prepared *forward_prepared = nullptr, *inverse_prepared = nullptr;
  cugeo_proj_workspace *forward_workspace = nullptr, *inverse_workspace = nullptr;
  check(cugeo_proj_prepare_cuda(forward, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &forward_prepared, &error),
        error, "prepare Mollweide polar forward");
  check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &inverse_prepared, &error),
        error, "prepare Mollweide polar inverse");
  check(cugeo_proj_workspace_create_for_count(forward_prepared, 1, 0, 0, nullptr,
                                           &forward_workspace, &error),
        error, "create Mollweide polar forward workspace");
  check(cugeo_proj_workspace_create_for_count(inverse_prepared, 1, 0, 0, nullptr,
                                           &inverse_workspace, &error),
        error, "create Mollweide polar inverse workspace");

  double *device_x = nullptr, *device_y = nullptr;
  uint8_t* device_status = nullptr;
  check_cuda(cudaMalloc(&device_x, sizeof(double)),
             "cudaMalloc Mollweide polar x");
  check_cuda(cudaMalloc(&device_y, sizeof(double)),
             "cudaMalloc Mollweide polar y");
  check_cuda(cudaMalloc(&device_status, 1),
             "cudaMalloc Mollweide polar status");

  auto execute = [&](cugeo_proj_prepared* prepared,
                     cugeo_proj_workspace* workspace, double input_x,
                     double input_y, const char* operation) {
    check_cuda(cudaMemcpyAsync(device_x, &input_x, sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "copy Mollweide polar x");
    check_cuda(cudaMemcpyAsync(device_y, &input_y, sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "copy Mollweide polar y");
    cugeo_proj_transform_io io{};
    io.abi_size = sizeof(io);
    io.x = contiguous(device_x, 1);
    io.y = contiguous(device_y, 1);
    io.out_x = contiguous(device_x, 1);
    io.out_y = contiguous(device_y, 1);
    io.status = contiguous_status(device_status, 1);
    cugeo_proj_execution* execution = nullptr;
    check(cugeo_proj_enqueue(prepared, workspace, &io,
                          reinterpret_cast<uintptr_t>(stream), &execution,
                          &error),
          error, operation);
    check(cugeo_proj_execution_wait(execution, &error), error,
          "wait Mollweide polar execution");
    cugeo_proj_execution_release(execution);
    std::array<double, 2> output{};
    uint8_t status = 0xff;
    check_cuda(cudaMemcpy(&output[0], device_x, sizeof(double),
                          cudaMemcpyDeviceToHost),
               "read Mollweide polar x");
    check_cuda(cudaMemcpy(&output[1], device_y, sizeof(double),
                          cudaMemcpyDeviceToHost),
               "read Mollweide polar y");
    check_cuda(cudaMemcpy(&status, device_status, 1, cudaMemcpyDeviceToHost),
               "read Mollweide polar status");
    if (status != CUGEO_PROJ_ROW_OK)
      fail(operation, "hard polar row did not return OK");
    return output;
  };

  // These forward values were evaluated independently from the exact
  // binary64 degree input with 90-digit Decimal arithmetic. Subtracting a
  // rounded radian latitude from pi/2 produces 0.30690916456076456 metres,
  // which violates the one-micrometre contract by 7.6 micrometres.
  constexpr double kInputLongitude = 173.0;
  constexpr double kInputLatitude = 89.99999999987547;
  constexpr double kExpectedX = 0.3069167933559421;
  constexpr double kExpectedY = 9009964.761231283;
  const auto projected = execute(forward_prepared, forward_workspace,
                                 kInputLongitude, kInputLatitude,
                                 "enqueue Mollweide polar forward");
  if (std::hypot(projected[0] - kExpectedX, projected[1] - kExpectedY) >
      kToleranceMetres)
    fail("Mollweide polar forward",
         "result differs from cancellation-free analytic oracle");

  // The expected inverse belongs to the rounded projected coordinate. It is
  // not the nominal (173, 89.99999999987547) forward input. Longitude remains
  // determinate because the rounded northing is strictly inside the pole.
  constexpr double kExpectedLongitude = 157.66984154345593;
  constexpr double kExpectedLatitude = 89.99999999985687;
  const auto recovered = execute(inverse_prepared, inverse_workspace,
                                 projected[0], projected[1],
                                 "enqueue Mollweide polar inverse");
  if (error_metres(recovered[0], recovered[1], kExpectedLongitude,
                   kExpectedLatitude, true) > kToleranceMetres)
    fail("Mollweide polar inverse",
         "result differs from the rounded-coordinate analytic inverse");

  const auto reprojected =
      execute(forward_prepared, forward_workspace, recovered[0], recovered[1],
              "enqueue Mollweide polar residual forward");
  if (std::hypot(reprojected[0] - projected[0],
                 reprojected[1] - projected[1]) > kToleranceMetres)
    fail("Mollweide polar inverse",
         "independent forward residual exceeds one micrometre");

  check_cuda(cudaFree(device_x), "cudaFree Mollweide polar x");
  check_cuda(cudaFree(device_y), "cudaFree Mollweide polar y");
  check_cuda(cudaFree(device_status),
             "cudaFree Mollweide polar status");
  cugeo_proj_workspace_release(forward_workspace);
  cugeo_proj_workspace_release(inverse_workspace);
  cugeo_proj_prepared_release(forward_prepared);
  cugeo_proj_prepared_release(inverse_prepared);
  cugeo_proj_plan_release(forward);
  cugeo_proj_plan_release(inverse);
}

}  // namespace

int main() {
  CUdevice device;
  CUcontext context;
  if (!open_primary_context(&device, &context)) return 77;
  const FailureScope harness_scope("world-regressions");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create non-default stream");
  for (const Profile& profile : kProfiles) {
    const FailureScope scope(profile_label(profile));
    run_mollweide_small_inverse_dispatch_regression(profile, context, stream);
    run_mollweide_polar_cancellation_regression(profile, context, stream);
  }
  run_eckert4_inverse_convergence_regression(context, stream);
  run_robinson_knot_regression(context, stream);
  check_cuda(cudaStreamDestroy(stream), "destroy non-default stream");
  cuDevicePrimaryCtxRelease(device);
  std::puts(
      "PASS: Robinson all-knot adjacent/material-side inverse matrix; Eckert "
      "IV fixed large-batch and bounded-solver convergence-transition inverse "
      "matrix; Mollweide n=32 exact/n=33 fallback contiguous offset, "
      "status/NaN, polar, and exact in-place matrix; Mollweide "
      "cancellation-free polar forward/inverse hard row");
  report_untested_profiles();
  return 0;
}
