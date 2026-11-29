// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Azimuthal and repair regressions: azimuthal radial transitions,
// Orthographic limbs and polar centres, Winkel Tripel inverse batches and
// small contiguous inverse batches of the polar stereographic, Hotine and
// oblique stereographic profiles.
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

void run_exact_polar_center_regression(const Profile& profile,
                                       double expected_latitude,
                                       CUcontext context, cudaStream_t stream) {
  if (!runtime_supports(profile, context)) return;
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, &error),
        error, "prepare exact polar-center regression");
  check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr,  &workspace, &error), error,
        "create exact polar-center workspace");
  double *device_x = nullptr, *device_y = nullptr;
  uint8_t* device_status = nullptr;
  check_cuda(cudaMalloc(&device_x, sizeof(double)),
             "cudaMalloc polar-center x");
  check_cuda(cudaMalloc(&device_y, sizeof(double)),
             "cudaMalloc polar-center y");
  check_cuda(cudaMalloc(&device_status, 1),
             "cudaMalloc polar-center status");
  const double zero = 0.0;
  check_cuda(cudaMemcpyAsync(device_x, &zero, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "copy polar-center x");
  check_cuda(cudaMemcpyAsync(device_y, &zero, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "copy polar-center y");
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
        error, "enqueue exact polar-center regression");
  check(cugeo_proj_execution_wait(execution, &error), error,
        "wait exact polar-center regression");
  cugeo_proj_execution_release(execution);
  double longitude = 0.0, latitude = 0.0;
  uint8_t status = 0xff;
  check_cuda(cudaMemcpy(&longitude, device_x, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read polar-center longitude");
  check_cuda(cudaMemcpy(&latitude, device_y, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read polar-center latitude");
  check_cuda(cudaMemcpy(&status, device_status, 1, cudaMemcpyDeviceToHost),
             "read polar-center status");
  if (status != CUGEO_PROJ_ROW_OK || longitude != 0.0 ||
      latitude != expected_latitude)
    fail("exact polar-center regression",
         "analytic centre did not recover (0, +/-90) with OK status");
  check_cuda(cudaFree(device_x), "cudaFree polar-center x");
  check_cuda(cudaFree(device_y), "cudaFree polar-center y");
  check_cuda(cudaFree(device_status),
             "cudaFree polar-center status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(inverse);
}


void run_azimuthal_radial_status_regression(const Profile& profile,
                                             CUcontext context,
                                             cudaStream_t stream) {
  struct RadialCase {
    const char* profile_name;
    std::array<double, 2> x;
    std::array<double, 2> y;
  };
  // Compensated physical-radius transitions. Row zero is the final accepted
  // binary64 point and row one moves a single component one ULP outside.
  constexpr RadialCase kCases[] = {
      {"ortho-equatorial",
       {556989.7807212716, 556989.7807212716},
       {6346611.268119634, 6346611.268119635}},
      {"gnom-equatorial",
       {19003796.094409265, 19003796.094409265},
       {-60587096.52311585, -60587096.52311586}},
      {"aeqd-south-polar",
       {-14382696.136732548, -14382696.13673255},
       {-13175727.827020695, -13175727.827020695}},
  };
  const RadialCase* selected = nullptr;
  for (const RadialCase& candidate : kCases) {
    if (std::strcmp(profile.name, candidate.profile_name) == 0) {
      selected = &candidate;
      break;
    }
  }
  if (selected == nullptr) return;
  if (!runtime_supports(profile, context)) return;

  constexpr size_t kCount = 2;
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, &error),
        error, "prepare azimuthal radial regression");
  check(cugeo_proj_workspace_create_for_count(prepared, kCount, 0, 0, nullptr,  &workspace,
                                           &error),
        error, "create azimuthal radial workspace");

  double *device_x = nullptr, *device_y = nullptr;
  double *device_out_x = nullptr, *device_out_y = nullptr;
  uint8_t *device_status = nullptr, *device_in_place_status = nullptr;
  check_cuda(cudaMalloc(&device_x, sizeof(selected->x)),
             "cudaMalloc radial x");
  check_cuda(cudaMalloc(&device_y, sizeof(selected->y)),
             "cudaMalloc radial y");
  check_cuda(cudaMalloc(&device_out_x, sizeof(selected->x)),
             "cudaMalloc radial out x");
  check_cuda(cudaMalloc(&device_out_y, sizeof(selected->y)),
             "cudaMalloc radial out y");
  check_cuda(cudaMalloc(&device_status, kCount),
             "cudaMalloc radial status");
  check_cuda(cudaMalloc(&device_in_place_status, kCount),
             "cudaMalloc radial in-place status");
  check_cuda(cudaMemcpyAsync(device_x, selected->x.data(), sizeof(selected->x),
                             cudaMemcpyHostToDevice, stream),
             "copy radial x");
  check_cuda(cudaMemcpyAsync(device_y, selected->y.data(), sizeof(selected->y),
                             cudaMemcpyHostToDevice, stream),
             "copy radial y");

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
        error, "enqueue azimuthal radial regression");
  check(cugeo_proj_execution_wait(execution, &error), error,
        "wait azimuthal radial regression");
  cugeo_proj_execution_release(execution);

  std::array<double, kCount> out_x{}, out_y{}, in_place_x{}, in_place_y{};
  std::array<uint8_t, kCount> status{}, in_place_status{};
  check_cuda(cudaMemcpy(out_x.data(), device_out_x, sizeof(out_x),
                        cudaMemcpyDeviceToHost),
             "read radial x");
  check_cuda(cudaMemcpy(out_y.data(), device_out_y, sizeof(out_y),
                        cudaMemcpyDeviceToHost),
             "read radial y");
  check_cuda(cudaMemcpy(status.data(), device_status, sizeof(status),
                        cudaMemcpyDeviceToHost),
             "read radial status");

  io.out_x = contiguous(device_x, kCount);
  io.out_y = contiguous(device_y, kCount);
  io.status = contiguous_status(device_in_place_status, kCount);
  execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution,
                        &error),
        error, "enqueue in-place azimuthal radial regression");
  check(cugeo_proj_execution_wait(execution, &error), error,
        "wait in-place azimuthal radial regression");
  cugeo_proj_execution_release(execution);
  check_cuda(cudaMemcpy(in_place_x.data(), device_x, sizeof(in_place_x),
                        cudaMemcpyDeviceToHost),
             "read in-place radial x");
  check_cuda(cudaMemcpy(in_place_y.data(), device_y, sizeof(in_place_y),
                        cudaMemcpyDeviceToHost),
             "read in-place radial y");
  check_cuda(cudaMemcpy(in_place_status.data(), device_in_place_status,
                        sizeof(in_place_status), cudaMemcpyDeviceToHost),
             "read in-place radial status");
  for (size_t row = 0; row < kCount; ++row) {
    const bool same_x =
        out_x[row] == in_place_x[row] ||
        (std::isnan(out_x[row]) && std::isnan(in_place_x[row]));
    const bool same_y =
        out_y[row] == in_place_y[row] ||
        (std::isnan(out_y[row]) && std::isnan(in_place_y[row]));
    if (status[row] != in_place_status[row] || !same_x || !same_y)
      fail("azimuthal radial regression",
           "contiguous exact in-place result differs from out-of-place");
  }
  if (status[0] != CUGEO_PROJ_ROW_OK || !std::isfinite(out_x[0]) ||
      !std::isfinite(out_y[0]))
    fail("azimuthal radial regression",
         "last-inside row was not finite with OK status");
  if (status[1] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN || !std::isnan(out_x[1]) ||
      !std::isnan(out_y[1]))
    fail("azimuthal radial regression",
         "first-outside row did not return OUT_OF_DOMAIN and NaNs");

  check_cuda(cudaFree(device_x), "cudaFree radial x");
  check_cuda(cudaFree(device_y), "cudaFree radial y");
  check_cuda(cudaFree(device_out_x), "cudaFree radial out x");
  check_cuda(cudaFree(device_out_y), "cudaFree radial out y");
  check_cuda(cudaFree(device_status), "cudaFree radial status");
  check_cuda(cudaFree(device_in_place_status),
             "cudaFree radial in-place status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(inverse);
}


void run_orthographic_limb_regression(const Profile& profile,
                                      CUcontext context,
                                      cudaStream_t stream) {
  constexpr size_t kLimbRows = 3;
  struct LimbCase {
    const char* profile_name;
    std::array<double, kLimbRows> x;
    std::array<double, kLimbRows> y;
    std::array<double, kLimbRows> longitude;
    std::array<double, kLimbRows> latitude;
  };
  // Generated independently with PROJ 9.5.1 explicit pipelines which retain
  // the registry's exact R=6371007.180918474. These points sit in the final
  // few parts per million of the qualified inverse disk, where Orthographic's
  // recovered depth is most sensitive to binary64 evaluation.
  constexpr LimbCase kCases[] = {
      {"ortho-equatorial",
       {6077850.258211361, -1530142.3727958607, -875742.9294008574},
       {-1910350.398505533, -6184526.56274108, -6310525.911737835},
       {89.94828633780163, -89.80181573299919, -89.45443738317006},
       {-17.44863072286974, -76.10317823248123, -82.09888830970927}},
      {"ortho-oblique",
       {-2439075.8262410057, -1514767.9619852554, -6017265.8531134045},
       {5885628.157039378, -6188310.220913584, -2093373.4223776949},
       {134.48818721519436, -120.03447054394384, -171.58824493445627},
       {56.88513397357548, -61.63907166480192, -17.302613584365947}},
      {"ortho-north-polar",
       {-2881801.288841628, 5567382.016842294, 5334798.975323472},
       {5681982.629048279, -3097412.9040285638, -3482750.027508866},
       {-153.1066809549857, 60.91062540676697, 56.86204231225446},
       {0.04693225396859502, 0.04339146611075521, 0.09199402587056685}},
      {"ortho-south-polar",
       {-3262793.9104503244, 5320885.755485937, -5965322.948426816},
       {5472100.1146316845, -3503978.597891033, -2237087.5103764758},
       {-30.805929236010403, 123.36622075103537, -110.55681490313171},
       {-0.0482061824107521, -0.05776825371159462, -0.08723468963327739}},
  };

  const LimbCase* selected = nullptr;
  for (const LimbCase& candidate : kCases) {
    if (std::strcmp(profile.name, candidate.profile_name) == 0) {
      selected = &candidate;
      break;
    }
  }
  if (selected == nullptr) return;
  if (!runtime_supports(profile, context)) return;

  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, &error),
        error, "prepare Orthographic limb regression");
  check(cugeo_proj_workspace_create_for_count(prepared, kLimbRows, 0, 0, nullptr,  &workspace,
                                           &error),
        error, "create Orthographic limb workspace");

  double *device_x = nullptr, *device_y = nullptr;
  uint8_t* device_status = nullptr;
  constexpr size_t kBytes = kLimbRows * sizeof(double);
  check_cuda(cudaMalloc(&device_x, kBytes), "cudaMalloc limb x");
  check_cuda(cudaMalloc(&device_y, kBytes), "cudaMalloc limb y");
  check_cuda(cudaMalloc(&device_status, kLimbRows),
             "cudaMalloc limb status");
  check_cuda(cudaMemcpyAsync(device_x, selected->x.data(), kBytes,
                             cudaMemcpyHostToDevice, stream),
             "copy limb x");
  check_cuda(cudaMemcpyAsync(device_y, selected->y.data(), kBytes,
                             cudaMemcpyHostToDevice, stream),
             "copy limb y");

  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = contiguous(device_x, kLimbRows);
  io.y = contiguous(device_y, kLimbRows);
  io.out_x = contiguous(device_x, kLimbRows);
  io.out_y = contiguous(device_y, kLimbRows);
  io.status = contiguous_status(device_status, kLimbRows);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution,
                        &error),
        error, "enqueue exact in-place Orthographic limb regression");
  check(cugeo_proj_execution_wait(execution, &error), error,
        "wait Orthographic limb regression");
  cugeo_proj_execution_release(execution);

  std::array<double, kLimbRows> longitude{}, latitude{};
  std::array<uint8_t, kLimbRows> status{};
  check_cuda(cudaMemcpy(longitude.data(), device_x, kBytes,
                        cudaMemcpyDeviceToHost),
             "read limb longitude");
  check_cuda(cudaMemcpy(latitude.data(), device_y, kBytes,
                        cudaMemcpyDeviceToHost),
             "read limb latitude");
  check_cuda(cudaMemcpy(status.data(), device_status, kLimbRows,
                        cudaMemcpyDeviceToHost),
             "read limb status");
  for (size_t row = 0; row < kLimbRows; ++row) {
    if (status[row] != CUGEO_PROJ_ROW_OK ||
        error_metres(longitude[row], latitude[row], selected->longitude[row],
                     selected->latitude[row], true) > kToleranceMetres)
      fail("Orthographic limb regression",
           "result differs from exact-radius PROJ oracle");
  }

  check_cuda(cudaFree(device_x), "cudaFree limb x");
  check_cuda(cudaFree(device_y), "cudaFree limb y");
  check_cuda(cudaFree(device_status), "cudaFree limb status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(inverse);
}


void run_wintri_contiguous_regression(CUcontext context,
                                      cudaStream_t stream) {
  constexpr size_t kSmallMaximumRows = 32;
  constexpr size_t kMaximumRows = 256;
  constexpr double kNearAxisProjectedX = 0.0625 * 1.25e-7;
  struct SmallProfile {
    Profile profile;
    double outline_x_max;
    double inverse_x_max;
    double inverse_y_max;
  };
  const SmallProfile profiles[] = {
      {{"repair", "wintri-conventional-small", kSphere,
        "+proj=wintri +lat_1=50.4597762521898 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
        {0, 0, 0, 0, 0, 0}, false},
       0x1.f3d583b7a619dp+23, 0x1.f3d583b7a61e0p+23,
       0x1.3168055b04c55p+23},
      {{"repair", "wintri-conventional-accepted-spelling-small", kSphere,
        "+proj=wintri +lat_1=50.459776252189805 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
        {0, 0, 0, 0, 0, 0}, false},
       0x1.f3d583b7a619dp+23, 0x1.f3d583b7a61e0p+23,
       0x1.3168055b04c55p+23},
      {{"repair", "wintri-lat1-zero-small", kSphere,
        "+proj=wintri +lat_1=0 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
        {0, 0, 0, 0, 0, 0}, false},
       0x1.3168055b04c12p+24, 0x1.3168055b04c34p+24,
       0x1.3168055b04c55p+23},
  };

  for (const SmallProfile& small : profiles) {
    const Profile& profile = small.profile;
    const FailureScope scope(profile_label(profile));
    cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
    cugeo_proj_plan* inverse = make_plan(profile, true, &error);
    cugeo_proj_prepared* prepared = nullptr;
    cugeo_proj_workspace* workspace = nullptr;
    check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                              &prepared, &error),
          error, "prepare small contiguous regression");
    check(cugeo_proj_workspace_create_for_count(prepared, kMaximumRows, 0, 0, nullptr,
                                             &workspace, &error),
          error, "create small contiguous workspace");

    std::array<double, kMaximumRows> input_x{}, input_y{};
    for (size_t row = 0; row < kMaximumRows; ++row) {
      switch (row % 10) {
        case 0:
          input_x[row] = 0.0;
          input_y[row] =
              std::nextafter(small.inverse_y_max,
                             std::numeric_limits<double>::infinity());
          break;
        case 1:
          input_x[row] =
              std::nextafter(small.inverse_x_max,
                             std::numeric_limits<double>::infinity());
          input_y[row] = 0.0;
          break;
        case 2:
          input_x[row] = 0.0;
          input_y[row] = 0.0;
          break;
        case 3:
          input_x[row] = 1'000'000.0;
          input_y[row] = 2'000'000.0;
          break;
        case 4:
          input_x[row] = -3'000'000.0;
          input_y[row] = 4'000'000.0;
          break;
        case 5:
          input_x[row] = std::numeric_limits<double>::quiet_NaN();
          input_y[row] = 1.0;
          break;
        case 6:
          input_x[row] =
              std::nextafter(small.outline_x_max,
                             std::numeric_limits<double>::infinity());
          input_y[row] = 0.0;
          break;
        case 7:
          input_x[row] =
              -std::nextafter(small.outline_x_max,
                              std::numeric_limits<double>::infinity());
          input_y[row] = -0.0;
          break;
        case 8:
          input_x[row] = kNearAxisProjectedX;
          input_y[row] = 2'000'000.0;
          break;
        default:
          input_x[row] = -kNearAxisProjectedX;
          input_y[row] = -2'000'000.0;
          break;
      }
    }

    double *device_x = nullptr, *device_y = nullptr;
    double *device_out_x = nullptr, *device_out_y = nullptr;
    uint8_t *device_status = nullptr, *device_in_place_status = nullptr;
    const size_t maximum_bytes = kMaximumRows * sizeof(double);
    check_cuda(cudaMalloc(&device_x, maximum_bytes),
               "cudaMalloc small x");
    check_cuda(cudaMalloc(&device_y, maximum_bytes),
               "cudaMalloc small y");
    check_cuda(cudaMalloc(&device_out_x, maximum_bytes),
               "cudaMalloc small out x");
    check_cuda(cudaMalloc(&device_out_y, maximum_bytes),
               "cudaMalloc small out y");
    check_cuda(cudaMalloc(&device_status, kMaximumRows),
               "cudaMalloc small status");
    check_cuda(cudaMalloc(&device_in_place_status, kMaximumRows),
               "cudaMalloc small in-place status");

    // Exercise every small specialization size, the first large-kernel size,
    // and the benchmark's 256-row batch without making this regression test
    // enqueue every intermediate count.
    for (size_t count_index = 0; count_index <= kSmallMaximumRows + 1;
         ++count_index) {
      const size_t count = count_index <= kSmallMaximumRows
                               ? count_index + 1
                               : kMaximumRows;
      const size_t bytes = count * sizeof(double);
      auto copy_inputs = [&]() {
        check_cuda(cudaMemcpyAsync(device_x, input_x.data(), bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "copy small x");
        check_cuda(cudaMemcpyAsync(device_y, input_y.data(), bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "copy small y");
      };
      auto enqueue = [&](double* out_x, double* out_y, uint8_t* status) {
        cugeo_proj_transform_io io{};
        io.abi_size = sizeof(io);
        io.x = contiguous(device_x, count);
        io.y = contiguous(device_y, count);
        io.out_x = contiguous(out_x, count);
        io.out_y = contiguous(out_y, count);
        io.status = contiguous_status(status, count);
        cugeo_proj_execution* execution = nullptr;
        check(cugeo_proj_enqueue(prepared, workspace, &io,
                              reinterpret_cast<uintptr_t>(stream), &execution,
                              &error),
              error, "enqueue small contiguous regression");
        check(cugeo_proj_execution_wait(execution, &error), error,
              "wait small contiguous regression");
        cugeo_proj_execution_release(execution);
      };

      std::array<double, kMaximumRows> out_x{}, out_y{}, in_place_x{},
          in_place_y{}, expected_x{}, expected_y{};
      std::array<uint8_t, kMaximumRows> status{}, in_place_status{},
          expected_status{};
      cugeo_proj_transform_io host_io{};
      host_io.abi_size = sizeof(host_io);
      host_io.x = contiguous(input_x.data(), count);
      host_io.y = contiguous(input_y.data(), count);
      host_io.out_x = contiguous(expected_x.data(), count);
      host_io.out_y = contiguous(expected_y.data(), count);
      host_io.status = contiguous_status(expected_status.data(), count);
      check(cugeo_proj_transform_host(inverse, &host_io, 0, 0, nullptr,  &error), error,
            "host oracle small contiguous regression");

      copy_inputs();
      enqueue(device_out_x, device_out_y, device_status);
      check_cuda(cudaMemcpy(out_x.data(), device_out_x, bytes,
                            cudaMemcpyDeviceToHost),
                 "read small out x");
      check_cuda(cudaMemcpy(out_y.data(), device_out_y, bytes,
                            cudaMemcpyDeviceToHost),
                 "read small out y");
      check_cuda(cudaMemcpy(status.data(), device_status, count,
                            cudaMemcpyDeviceToHost),
                 "read small status");

      copy_inputs();
      enqueue(device_x, device_y, device_in_place_status);
      check_cuda(cudaMemcpy(in_place_x.data(), device_x, bytes,
                            cudaMemcpyDeviceToHost),
                 "read small in-place x");
      check_cuda(cudaMemcpy(in_place_y.data(), device_y, bytes,
                            cudaMemcpyDeviceToHost),
                 "read small in-place y");
      check_cuda(cudaMemcpy(in_place_status.data(), device_in_place_status,
                            count, cudaMemcpyDeviceToHost),
                 "read small in-place status");

      for (size_t row = 0; row < count; ++row) {
        constexpr uint8_t expected_class_status[] = {
            CUGEO_PROJ_ROW_OUT_OF_DOMAIN, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
            CUGEO_PROJ_ROW_OK,            CUGEO_PROJ_ROW_OK,
            CUGEO_PROJ_ROW_OK,            CUGEO_PROJ_ROW_INVALID_INPUT,
            CUGEO_PROJ_ROW_OUT_OF_DOMAIN, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
            CUGEO_PROJ_ROW_OK,            CUGEO_PROJ_ROW_OK,
        };
        if (expected_status[row] != expected_class_status[row % 10])
          fail("contiguous regression",
               "host PROJ status differs from the expected row class");
        const bool same_x =
            out_x[row] == in_place_x[row] ||
            (std::isnan(out_x[row]) && std::isnan(in_place_x[row]));
        const bool same_y =
            out_y[row] == in_place_y[row] ||
            (std::isnan(out_y[row]) && std::isnan(in_place_y[row]));
        if (status[row] != in_place_status[row] || !same_x || !same_y)
          fail("contiguous regression",
               "exact in-place result differs from out-of-place result");
        if (status[row] != expected_status[row])
          fail("contiguous regression",
               "CUDA status differs from independent host PROJ");
        if (status[row] == CUGEO_PROJ_ROW_OK) {
          if (error_metres(out_x[row], out_y[row], expected_x[row],
                           expected_y[row], true) > kToleranceMetres)
            fail("contiguous regression",
                 "CUDA result differs from independent host PROJ by more than one micrometre");
          if (row % 10 >= 8 &&
              (out_x[row] != 0.0 ||
               std::signbit(out_x[row]) != std::signbit(input_x[row])))
            fail("contiguous regression",
                 "near-axis shortcut did not preserve signed central-meridian zero");
        } else if (!std::isnan(out_x[row]) || !std::isnan(out_y[row])) {
          fail("contiguous regression",
               "failed CUDA row did not produce two NaNs");
        }
      }
      if (status[0] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
          !std::isnan(out_x[0]) || !std::isnan(out_y[0]))
        fail("contiguous regression",
             "nextafter beyond inverse y maximum was not OUT_OF_DOMAIN");
      if (count > 1 &&
          (status[1] != CUGEO_PROJ_ROW_OUT_OF_DOMAIN ||
           !std::isnan(out_x[1]) || !std::isnan(out_y[1])))
        fail("contiguous regression",
             "nextafter beyond inverse x maximum was not OUT_OF_DOMAIN");
    }

    check_cuda(cudaFree(device_x), "cudaFree small x");
    check_cuda(cudaFree(device_y), "cudaFree small y");
    check_cuda(cudaFree(device_out_x), "cudaFree small out x");
    check_cuda(cudaFree(device_out_y), "cudaFree small out y");
    check_cuda(cudaFree(device_status), "cudaFree small status");
    check_cuda(cudaFree(device_in_place_status),
               "cudaFree small in-place status");
    cugeo_proj_workspace_release(workspace);
    cugeo_proj_prepared_release(prepared);
    cugeo_proj_plan_release(inverse);
  }
}


void run_small_inverse_contiguous_regression(const Profile& profile,
                                             CUcontext context,
                                             cudaStream_t stream) {
  const bool polar =
      std::strcmp(profile.artifact, "conformal") == 0 &&
      std::strncmp(profile.name, "polar-stereographic-", 20) == 0;
  const bool omerc = std::strcmp(profile.artifact, "specialized") == 0 &&
                     std::strncmp(profile.name, "omerc-", 6) == 0;
  const bool sterea = std::strcmp(profile.artifact, "repair") == 0 &&
                      std::strncmp(profile.name, "sterea-", 7) == 0;
  if (!polar && !omerc && !sterea) return;
  if (!runtime_supports(profile, context)) return;

  constexpr size_t kCount = 32;
  constexpr size_t kBytes = kCount * sizeof(double);
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  cugeo_proj_plan* forward = make_plan(profile, false, &error);
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);

  std::array<double, kCount> longitude{}, latitude{}, projected_x{},
      projected_y{}, expected_x{}, expected_y{};
  std::array<uint8_t, kCount> forward_status{}, expected_status{};
  for (size_t row = 0; row < kCount; ++row) {
    const size_t seed = row % 3;
    longitude[row] = profile.geographic[2 * seed];
    latitude[row] = profile.geographic[2 * seed + 1];
  }
  cugeo_proj_transform_io host_forward{};
  host_forward.abi_size = sizeof(host_forward);
  host_forward.x = contiguous(longitude.data(), kCount);
  host_forward.y = contiguous(latitude.data(), kCount);
  host_forward.out_x = contiguous(projected_x.data(), kCount);
  host_forward.out_y = contiguous(projected_y.data(), kCount);
  host_forward.status = contiguous_status(forward_status.data(), kCount);
  check(cugeo_proj_transform_host(forward, &host_forward, 0, 0, nullptr,  &error), error,
        "host forward small inverse seed");

  cugeo_proj_transform_io host_inverse{};
  host_inverse.abi_size = sizeof(host_inverse);
  host_inverse.x = contiguous(projected_x.data(), kCount);
  host_inverse.y = contiguous(projected_y.data(), kCount);
  host_inverse.out_x = contiguous(expected_x.data(), kCount);
  host_inverse.out_y = contiguous(expected_y.data(), kCount);
  host_inverse.status = contiguous_status(expected_status.data(), kCount);
  check(cugeo_proj_transform_host(inverse, &host_inverse, 0, 0, nullptr,  &error), error,
        "host oracle small inverse contiguous");
  for (size_t row = 0; row < kCount; ++row) {
    if (forward_status[row] != CUGEO_PROJ_ROW_OK ||
        expected_status[row] != CUGEO_PROJ_ROW_OK)
      fail("small inverse contiguous",
           "registered interior seed was rejected by host PROJ");
  }

  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(inverse, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, &error),
        error, "prepare small inverse contiguous");
  check(cugeo_proj_workspace_create_for_count(prepared, kCount, 0, 0, nullptr,  &workspace,
                                           &error),
        error, "create small inverse contiguous workspace");

  double *device_x = nullptr, *device_y = nullptr;
  double *device_out_x = nullptr, *device_out_y = nullptr;
  uint8_t *device_status = nullptr, *device_in_place_status = nullptr;
  check_cuda(cudaMalloc(&device_x, kBytes), "cudaMalloc small x");
  check_cuda(cudaMalloc(&device_y, kBytes), "cudaMalloc small y");
  check_cuda(cudaMalloc(&device_out_x, kBytes),
             "cudaMalloc small out x");
  check_cuda(cudaMalloc(&device_out_y, kBytes),
             "cudaMalloc small out y");
  check_cuda(cudaMalloc(&device_status, kCount),
             "cudaMalloc small status");
  check_cuda(cudaMalloc(&device_in_place_status, kCount),
             "cudaMalloc small in-place status");

  auto copy_inputs = [&]() {
    check_cuda(cudaMemcpyAsync(device_x, projected_x.data(), kBytes,
                               cudaMemcpyHostToDevice, stream),
               "copy small inverse x");
    check_cuda(cudaMemcpyAsync(device_y, projected_y.data(), kBytes,
                               cudaMemcpyHostToDevice, stream),
               "copy small inverse y");
  };
  auto enqueue = [&](double* out_x, double* out_y, uint8_t* status) {
    cugeo_proj_transform_io io{};
    io.abi_size = sizeof(io);
    io.x = contiguous(device_x, kCount);
    io.y = contiguous(device_y, kCount);
    io.out_x = contiguous(out_x, kCount);
    io.out_y = contiguous(out_y, kCount);
    io.status = contiguous_status(status, kCount);
    cugeo_proj_execution* execution = nullptr;
    check(cugeo_proj_enqueue(prepared, workspace, &io,
                          reinterpret_cast<uintptr_t>(stream), &execution,
                          &error),
          error, "enqueue small inverse contiguous");
    check(cugeo_proj_execution_wait(execution, &error), error,
          "wait small inverse contiguous");
    cugeo_proj_execution_release(execution);
  };

  std::array<double, kCount> out_x{}, out_y{}, in_place_x{}, in_place_y{};
  std::array<uint8_t, kCount> status{}, in_place_status{};
  copy_inputs();
  enqueue(device_out_x, device_out_y, device_status);
  check_cuda(cudaMemcpy(out_x.data(), device_out_x, kBytes,
                        cudaMemcpyDeviceToHost),
             "read small inverse out x");
  check_cuda(cudaMemcpy(out_y.data(), device_out_y, kBytes,
                        cudaMemcpyDeviceToHost),
             "read small inverse out y");
  check_cuda(cudaMemcpy(status.data(), device_status, kCount,
                        cudaMemcpyDeviceToHost),
             "read small inverse status");

  copy_inputs();
  enqueue(device_x, device_y, device_in_place_status);
  check_cuda(cudaMemcpy(in_place_x.data(), device_x, kBytes,
                        cudaMemcpyDeviceToHost),
             "read small inverse in-place x");
  check_cuda(cudaMemcpy(in_place_y.data(), device_y, kBytes,
                        cudaMemcpyDeviceToHost),
             "read small inverse in-place y");
  check_cuda(cudaMemcpy(in_place_status.data(), device_in_place_status, kCount,
                        cudaMemcpyDeviceToHost),
             "read small inverse in-place status");

  for (size_t row = 0; row < kCount; ++row) {
    if (status[row] != expected_status[row] ||
        in_place_status[row] != status[row])
      fail("small inverse contiguous",
           "CUDA status differs from independent host PROJ");
    if (error_metres(out_x[row], out_y[row], expected_x[row], expected_y[row],
                     true) > kToleranceMetres)
      fail("small inverse contiguous",
           "CUDA result differs from independent host PROJ by more than one micrometre");
    if (in_place_x[row] != out_x[row] || in_place_y[row] != out_y[row])
      fail("small inverse contiguous",
           "exact in-place result differs from out-of-place result");
  }

  check_cuda(cudaFree(device_x), "cudaFree small x");
  check_cuda(cudaFree(device_y), "cudaFree small y");
  check_cuda(cudaFree(device_out_x), "cudaFree small out x");
  check_cuda(cudaFree(device_out_y), "cudaFree small out y");
  check_cuda(cudaFree(device_status), "cudaFree small status");
  check_cuda(cudaFree(device_in_place_status),
             "cudaFree small in-place status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(inverse);
  cugeo_proj_plan_release(forward);
}

}  // namespace

int main() {
  CUdevice device;
  CUcontext context;
  if (!open_primary_context(&device, &context)) return 77;
  const FailureScope harness_scope("azimuthal-repair-regressions");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create non-default stream");
  for (const Profile& profile : kProfiles) {
    const FailureScope scope(profile_label(profile));
    run_small_inverse_contiguous_regression(profile, context, stream);
    if (std::strcmp(profile.artifact, "azimuthal") == 0)
      run_azimuthal_radial_status_regression(profile, context, stream);
    if (std::strncmp(profile.name, "ortho-", 6) == 0)
      run_orthographic_limb_regression(profile, context, stream);
    if (std::strcmp(profile.name, "ortho-north-polar") == 0)
      run_exact_polar_center_regression(profile, 90.0, context, stream);
    if (std::strcmp(profile.name, "ortho-south-polar") == 0)
      run_exact_polar_center_regression(profile, -90.0, context, stream);
  }
  run_wintri_contiguous_regression(context, stream);
  check_cuda(cudaStreamDestroy(stream), "destroy non-default stream");
  cuDevicePrimaryCtxRelease(device);
  std::puts(
      "PASS: compensated azimuthal radial transitions; Orthographic "
      "exact-radius limb matrix and exact polar centres; Winkel inverse "
      "n=1..33/256 contiguous boundary and near-axis matrix; Polar, Hotine, "
      "and Oblique Stereographic inverse n=32 contiguous exact-profile matrix");
  report_untested_profiles();
  return 0;
}
