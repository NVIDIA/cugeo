// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Equal-area regressions: the LAEA exact-profile layout anchors and the
// AEA, CEA and LAEA contiguous exact in-place matrix.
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

void run_laea_exact_profile_layout_regression(const Profile& profile,
                                              CUcontext context,
                                              cudaStream_t stream) {
  if (std::strcmp(profile.name, "laea-oblique") != 0) return;
  if (!runtime_supports(profile, context)) return;

  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* forward = make_plan(profile, false, &error);
  Rows rows = forward_rows(profile);
  rows.x[0] = -0x1.32ab712e84000p+6;
  rows.y[0] = -0x1.6460c0b825cccp+6;
  Result expected = host_oracle(profile, forward, rows, &error);
  // Stable analytic EPSG:9820 value. PROJ and the generic logarithmic
  // authalic-q path are both about 0.989 micrometres away at this polar row.
  expected.x[0] = -0x1.aa1d5e5185311p+17;
  expected.y[0] = -0x1.5850debc9d8edp+23;

  // Exercise the descriptor kernel with positive-stride AoS inputs and both
  // out-of-place and exact in-place coordinate storage.
  run_strided(profile, forward, rows, expected, false, false, context, stream,
              &error);
  run_strided(profile, forward, rows, expected, false, true, context, stream,
              &error);

  constexpr size_t kBytes = kRows * sizeof(double);
  double *device_x = nullptr, *device_y = nullptr;
  double *device_out_x = nullptr, *device_out_y = nullptr;
  uint8_t *device_status = nullptr, *device_input_validity = nullptr;
  uint8_t* device_output_validity = nullptr;
  check_cuda(cudaMalloc(&device_x, kBytes),
             "cudaMalloc LAEA validity x");
  check_cuda(cudaMalloc(&device_y, kBytes),
             "cudaMalloc LAEA validity y");
  check_cuda(cudaMalloc(&device_out_x, kBytes),
             "cudaMalloc LAEA validity out x");
  check_cuda(cudaMalloc(&device_out_y, kBytes),
             "cudaMalloc LAEA validity out y");
  check_cuda(cudaMalloc(&device_status, kRows),
             "cudaMalloc LAEA validity status");
  check_cuda(cudaMalloc(&device_input_validity, 1),
             "cudaMalloc LAEA input validity");
  check_cuda(cudaMalloc(&device_output_validity, 4),
             "cudaMalloc LAEA output validity");
  check_cuda(cudaMemsetAsync(device_output_validity, 0, 4, stream),
             "clear LAEA output validity words");
  uint8_t output_validity = 0x5a;
  check_cuda(cudaMemcpyAsync(device_x, rows.x.data(), kBytes,
                             cudaMemcpyHostToDevice, stream),
             "copy LAEA validity x");
  check_cuda(cudaMemcpyAsync(device_y, rows.y.data(), kBytes,
                             cudaMemcpyHostToDevice, stream),
             "copy LAEA validity y");
  check_cuda(cudaMemcpyAsync(device_input_validity, &rows.validity, 1,
                             cudaMemcpyHostToDevice, stream),
             "copy LAEA input validity");
  check_cuda(cudaMemcpyAsync(device_output_validity, &output_validity, 1,
                             cudaMemcpyHostToDevice, stream),
             "copy LAEA output validity");

  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(forward, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, &error),
        error, "prepare LAEA validity plan");
  check(cugeo_proj_workspace_create_for_count(prepared, kRows, 0, 0, nullptr,  &workspace, &error),
        error, "create LAEA validity workspace");
  cugeo_proj_bitmap input_bitmap{sizeof(cugeo_proj_bitmap), 0, device_input_validity,
                              1, kValidityBitOffset, kRows};
  cugeo_proj_bitmap output_bitmap{sizeof(cugeo_proj_bitmap), 0,
                               device_output_validity, 4, kValidityBitOffset,
                               kRows};
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = buffer(device_x, kBytes, 0, sizeof(double), kRows);
  io.y = buffer(device_y, kBytes, 0, sizeof(double), kRows);
  io.out_x = buffer(device_out_x, kBytes, 0, sizeof(double), kRows);
  io.out_y = buffer(device_out_y, kBytes, 0, sizeof(double), kRows);
  io.input_validity = &input_bitmap;
  io.output_validity = &output_bitmap;
  io.status = statuses(device_status, kRows, 0, 1, kRows);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution, &error),
        error, "enqueue LAEA contiguous validity");
  check(cugeo_proj_execution_wait(execution, &error), error,
        "wait LAEA contiguous validity");
  cugeo_proj_execution_release(execution);

  std::array<double, kRows> got_x{}, got_y{};
  std::array<uint8_t, kRows> got_status{};
  check_cuda(cudaMemcpy(got_x.data(), device_out_x, kBytes,
                        cudaMemcpyDeviceToHost),
             "read LAEA validity out x");
  check_cuda(cudaMemcpy(got_y.data(), device_out_y, kBytes,
                        cudaMemcpyDeviceToHost),
             "read LAEA validity out y");
  check_cuda(cudaMemcpy(got_status.data(), device_status, kRows,
                        cudaMemcpyDeviceToHost),
             "read LAEA validity status");
  check_cuda(cudaMemcpy(&output_validity, device_output_validity, 1,
                        cudaMemcpyDeviceToHost),
             "read LAEA output validity");
  if (output_validity != expected.validity)
    fail("contiguous validity",
         "output validity bitmap differs from declared oracle");
  for (size_t row = 0; row < kRows; ++row) {
    if (got_status[row] != expected.status[row])
      fail("contiguous validity",
           "CUDA status differs from declared oracle");
    if (got_status[row] == CUGEO_PROJ_ROW_OK) {
      if (error_metres(got_x[row], got_y[row], expected.x[row],
                       expected.y[row], false) > kToleranceMetres)
        fail("contiguous validity",
             "result differs from declared oracle");
    } else if (!std::isnan(got_x[row]) || !std::isnan(got_y[row])) {
      fail("contiguous validity",
           "failed row did not produce two NaNs");
    }
  }

  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(forward);
  check_cuda(cudaFree(device_x), "cudaFree LAEA validity x");
  check_cuda(cudaFree(device_y), "cudaFree LAEA validity y");
  check_cuda(cudaFree(device_out_x), "cudaFree LAEA validity out x");
  check_cuda(cudaFree(device_out_y), "cudaFree LAEA validity out y");
  check_cuda(cudaFree(device_status), "cudaFree LAEA validity status");
  check_cuda(cudaFree(device_input_validity),
             "cudaFree LAEA input validity");
  check_cuda(cudaFree(device_output_validity),
             "cudaFree LAEA output validity");
}


void run_equal_area_contiguous_regression(const Profile& profile,
                                          CUcontext context,
                                          cudaStream_t stream) {
  const bool selected =
      std::strcmp(profile.name, "aea-ellipsoidal-north") == 0 ||
      std::strcmp(profile.name, "aea-niwa-signed-cone") == 0 ||
      std::strcmp(profile.name, "cea-ellipsoidal") == 0 ||
      std::strcmp(profile.name, "laea-equatorial") == 0 ||
      std::strcmp(profile.name, "laea-oblique") == 0;
  if (!selected) return;
  if (!runtime_supports(profile, context)) return;

  constexpr size_t kCount = 8;
  constexpr size_t kBytes = kCount * sizeof(double);
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* forward = make_plan(profile, false, &error);
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);
  std::array<double, kCount> longitude{}, latitude{}, projected_x{},
      projected_y{}, recovered_longitude{}, recovered_latitude{};
  std::array<uint8_t, kCount> forward_status{}, inverse_status{};
  const bool stable_laea_polar = std::strcmp(profile.name, "laea-oblique") == 0;
  if (stable_laea_polar) {
    longitude = {10.0, 180.0, -180.0, -169.2284566283226,
                 -169.91939807713496,
                 -0x1.540649cf44cccp+7,
                 -0x1.50a30f711f333p+7,
                 -0x1.5afd338a18666p+7};
    latitude = {90.0, 89.999999, -89.999999, -34.71842308596242,
                -35.22447573111858,
                -0x1.17fef92ef0000p+5,
                -0x1.32dccbef94000p+5,
                -0x1.068be99821999p+5};
  } else {
    for (size_t row = 0; row < 3; ++row) {
      longitude[row] = profile.geographic[2 * row];
      latitude[row] = profile.geographic[2 * row + 1];
    }
    for (size_t row = 3; row < kCount; ++row) {
      longitude[row] = longitude[0];
      latitude[row] = latitude[0];
    }
  }

  cugeo_proj_transform_io host_io{};
  host_io.abi_size = sizeof(host_io);
  host_io.x = contiguous(longitude.data(), kCount);
  host_io.y = contiguous(latitude.data(), kCount);
  host_io.out_x = contiguous(projected_x.data(), kCount);
  host_io.out_y = contiguous(projected_y.data(), kCount);
  host_io.status = contiguous_status(forward_status.data(), kCount);
  check(cugeo_proj_transform_host(forward, &host_io, 0, 0, nullptr,  &error), error,
        "host oracle equal-area contiguous forward");

  host_io.x = contiguous(projected_x.data(), kCount);
  host_io.y = contiguous(projected_y.data(), kCount);
  host_io.out_x = contiguous(recovered_longitude.data(), kCount);
  host_io.out_y = contiguous(recovered_latitude.data(), kCount);
  host_io.status = contiguous_status(inverse_status.data(), kCount);
  check(cugeo_proj_transform_host(inverse, &host_io, 0, 0, nullptr,  &error), error,
        "host oracle equal-area contiguous inverse");
  if (stable_laea_polar) {
    // Cancellation-free EPSG:9820 authalic polar anchors. PROJ 9.5.1 loses
    // centimetres on these rows, so the independent qualification generator
    // records that drift and supplies the same analytic contract values.
    projected_x = {0.0, 0.021894527041861, 0.04195124599305929,
                   -11676544.947093498, -3598667.9357640896,
                   0x1.84ab76c855624p+23,
                   -0x1.1c5edd4d51878p+22,
                   0x1.3b206cfb284e0p+23};
    projected_y = {5891056.989222508, 5891057.086664387,
                   -11287623.549967114, 5116320.643114996,
                   -12214859.670100506,
                   0x1.34132745f2177p+19,
                   -0x1.697d8005fa782p+23,
                   0x1.c74b67d18f6bbp+22};
    recovered_longitude = longitude;
    recovered_latitude = latitude;
    recovered_longitude[3] = -0x1.5274f84466644p+7;
    recovered_latitude[3] = -0x1.15bf549a57300p+5;
    recovered_longitude[4] = -0x1.53d6bb58429a9p+7;
    recovered_latitude[4] = -0x1.19cbb9ee9f286p+5;
    recovered_longitude[5] = -0x1.540649cf43f0ap+7;
    recovered_latitude[5] = -0x1.17fef92ef0240p+5;
    recovered_longitude[6] = -0x1.50a30f711f334p+7;
    recovered_latitude[6] = -0x1.32dccbef93ff8p+5;
    recovered_longitude[7] = -0x1.5afd338a18669p+7;
    recovered_latitude[7] = -0x1.068be99821992p+5;
    forward_status = {CUGEO_PROJ_ROW_OK, CUGEO_PROJ_ROW_OK, CUGEO_PROJ_ROW_OK};
    inverse_status = forward_status;
  }

  auto exercise = [&](cugeo_proj_plan* plan,
                      const std::array<double, kCount>& input_x,
                      const std::array<double, kCount>& input_y,
                      const std::array<double, kCount>& expected_x,
                      const std::array<double, kCount>& expected_y,
                      const std::array<uint8_t, kCount>& expected_status,
                      bool inverse_direction) {
    cugeo_proj_prepared* prepared = nullptr;
    cugeo_proj_workspace* workspace = nullptr;
    check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                              &prepared, &error),
          error, "prepare equal-area contiguous");
    check(cugeo_proj_workspace_create_for_count(prepared, kCount, 0, 0, nullptr,  &workspace,
                                             &error),
          error, "create equal-area contiguous workspace");

    double *device_x = nullptr, *device_y = nullptr;
    double *device_out_x = nullptr, *device_out_y = nullptr;
    uint8_t *device_status = nullptr, *device_in_place_status = nullptr;
    check_cuda(cudaMalloc(&device_x, kBytes),
               "cudaMalloc equal-area x");
    check_cuda(cudaMalloc(&device_y, kBytes),
               "cudaMalloc equal-area y");
    check_cuda(cudaMalloc(&device_out_x, kBytes),
               "cudaMalloc equal-area out x");
    check_cuda(cudaMalloc(&device_out_y, kBytes),
               "cudaMalloc equal-area out y");
    check_cuda(cudaMalloc(&device_status, kCount),
               "cudaMalloc equal-area status");
    check_cuda(cudaMalloc(&device_in_place_status, kCount),
               "cudaMalloc equal-area in-place status");

    auto copy_inputs = [&]() {
      check_cuda(cudaMemcpyAsync(device_x, input_x.data(), kBytes,
                                 cudaMemcpyHostToDevice, stream),
                 "copy equal-area x");
      check_cuda(cudaMemcpyAsync(device_y, input_y.data(), kBytes,
                                 cudaMemcpyHostToDevice, stream),
                 "copy equal-area y");
    };
    auto enqueue = [&](double* output_x, double* output_y, uint8_t* status) {
      cugeo_proj_transform_io io{};
      io.abi_size = sizeof(io);
      io.x = contiguous(device_x, kCount);
      io.y = contiguous(device_y, kCount);
      io.out_x = contiguous(output_x, kCount);
      io.out_y = contiguous(output_y, kCount);
      io.status = contiguous_status(status, kCount);
      cugeo_proj_execution* execution = nullptr;
      check(cugeo_proj_enqueue(prepared, workspace, &io,
                            reinterpret_cast<uintptr_t>(stream), &execution,
                            &error),
            error, "enqueue equal-area contiguous");
      check(cugeo_proj_execution_wait(execution, &error), error,
            "wait equal-area contiguous");
      cugeo_proj_execution_release(execution);
    };

    std::array<double, kCount> out_x{}, out_y{}, in_place_x{}, in_place_y{};
    std::array<uint8_t, kCount> status{}, in_place_status{};
    copy_inputs();
    enqueue(device_out_x, device_out_y, device_status);
    check_cuda(cudaMemcpy(out_x.data(), device_out_x, kBytes,
                          cudaMemcpyDeviceToHost),
               "read equal-area out x");
    check_cuda(cudaMemcpy(out_y.data(), device_out_y, kBytes,
                          cudaMemcpyDeviceToHost),
               "read equal-area out y");
    check_cuda(cudaMemcpy(status.data(), device_status, kCount,
                          cudaMemcpyDeviceToHost),
               "read equal-area status");

    copy_inputs();
    enqueue(device_x, device_y, device_in_place_status);
    check_cuda(cudaMemcpy(in_place_x.data(), device_x, kBytes,
                          cudaMemcpyDeviceToHost),
               "read equal-area in-place x");
    check_cuda(cudaMemcpy(in_place_y.data(), device_y, kBytes,
                          cudaMemcpyDeviceToHost),
               "read equal-area in-place y");
    check_cuda(cudaMemcpy(in_place_status.data(), device_in_place_status,
                          kCount, cudaMemcpyDeviceToHost),
               "read equal-area in-place status");

    for (size_t row = 0; row < kCount; ++row) {
      if (status[row] != expected_status[row] ||
          in_place_status[row] != status[row])
        fail("equal-area contiguous",
             "CUDA status differs from the declared oracle");
      if (in_place_x[row] != out_x[row] || in_place_y[row] != out_y[row])
        fail("equal-area contiguous",
             "exact in-place result differs from out-of-place result");
      if (status[row] == CUGEO_PROJ_ROW_OK) {
        const double row_error =
            error_metres(out_x[row], out_y[row], expected_x[row],
                         expected_y[row], inverse_direction);
        if (row_error > kToleranceMetres) {
          char detail[192]{};
          std::snprintf(
              detail, sizeof(detail),
              "%s row %zu differs by %.17g m: got=(%.17g, %.17g), "
              "expected=(%.17g, %.17g)",
              inverse_direction ? "inverse" : "forward", row, row_error,
              out_x[row], out_y[row], expected_x[row], expected_y[row]);
          fail("equal-area contiguous", detail);
        }
      }
    }

    check_cuda(cudaFree(device_x), "cudaFree equal-area x");
    check_cuda(cudaFree(device_y), "cudaFree equal-area y");
    check_cuda(cudaFree(device_out_x), "cudaFree equal-area out x");
    check_cuda(cudaFree(device_out_y), "cudaFree equal-area out y");
    check_cuda(cudaFree(device_status), "cudaFree equal-area status");
    check_cuda(cudaFree(device_in_place_status),
               "cudaFree equal-area in-place status");
    cugeo_proj_workspace_release(workspace);
    cugeo_proj_prepared_release(prepared);
  };

  exercise(forward, longitude, latitude, projected_x, projected_y,
           forward_status, false);
  exercise(inverse, projected_x, projected_y, recovered_longitude,
           recovered_latitude, inverse_status, true);
  cugeo_proj_plan_release(inverse);
  cugeo_proj_plan_release(forward);
}

}  // namespace

int main() {
  CUdevice device;
  CUcontext context;
  if (!open_primary_context(&device, &context)) return 77;
  const FailureScope harness_scope("equal-area-regressions");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create non-default stream");
  for (const Profile& profile : kProfiles) {
    const FailureScope scope(profile_label(profile));
    run_laea_exact_profile_layout_regression(profile, context, stream);
    run_equal_area_contiguous_regression(profile, context, stream);
  }
  check_cuda(cudaStreamDestroy(stream), "destroy non-default stream");
  cuDevicePrimaryCtxRelease(device);
  std::puts(
      "PASS: LAEA exact-profile layout anchors; AEA/CEA/LAEA contiguous exact "
      "in-place matrix including bilateral analytic LAEA polar-cap anchors");
  report_untested_profiles();
  return 0;
}
