// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/helmert.h"
#include "cuda_api_error_probes.h"
#include "support/cuda_harness.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <iterator>

namespace {

using cugeo_proj_test::buffer;
using cugeo_proj_test::check;
using cugeo_proj_test::check_cuda;
using cugeo_proj_test::check_driver;
using cugeo_proj_test::contiguous;
using cugeo_proj_test::contiguous_status;
using cugeo_proj_test::expect;
using cugeo_proj_test::fail;
using cugeo_proj_test::FailureScope;
using cugeo_proj_test::Geographic3;
using cugeo_proj_test::statuses;
using cugeo_proj_test::StatusSlot;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kEarthRadius = 6378137.0;
constexpr double kToleranceMetres = 1.0e-6;

__global__ void helmert_launch_error_probe() {}

double geographic_error_metres(double got_lon, double got_lat,
                               double expected_lon, double expected_lat) {
  const double latitude = expected_lat * kPi / 180.0;
  const double delta_lon =
      std::remainder(got_lon - expected_lon, 360.0) * std::cos(latitude);
  return kEarthRadius * kPi / 180.0 *
         std::hypot(delta_lon, got_lat - expected_lat);
}

cugeo_proj_helmert_plan_v1 helmert_plan(uint32_t profile, uint32_t direction,
                                    uint32_t epoch_mode, double epoch,
                                    cugeo_proj_error* error) {
  cugeo_proj_helmert_profile_options_v1 options{};
  options.abi_size = sizeof(options);
  options.profile = profile;
  options.direction = direction;
  options.epoch_mode = epoch_mode;
  options.coordinate_epoch_year = epoch;
  cugeo_proj_helmert_plan_v1 plan{};
  check(cugeo_proj_helmert_plan_from_profile_v1(&options, &plan, error), *error,
        "create exact Helmert profile");
  return plan;
}

void run_helmert_scalar(uint32_t profile, uint32_t direction,
                        uint32_t epoch_mode, double epoch,
                        Geographic3 input, Geographic3 expected,
                        CUcontext context, cudaStream_t stream,
                        bool fixed_q62 = false) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  auto plan = helmert_plan(profile, direction, epoch_mode, epoch, &error);
  double *lon = nullptr, *lat = nullptr, *height = nullptr, *row_epoch = nullptr;
  double *out_lon = nullptr, *out_lat = nullptr, *out_height = nullptr,
         *out_epoch = nullptr;
  uint8_t* status = nullptr;
  check_cuda(cudaMalloc(&lon, sizeof(double)), "Helmert scalar malloc lon");
  check_cuda(cudaMalloc(&lat, sizeof(double)), "Helmert scalar malloc lat");
  check_cuda(cudaMalloc(&height, sizeof(double)),
             "Helmert scalar malloc height");
  check_cuda(cudaMalloc(&out_lon, sizeof(double)),
             "Helmert scalar malloc output lon");
  check_cuda(cudaMalloc(&out_lat, sizeof(double)),
             "Helmert scalar malloc output lat");
  check_cuda(cudaMalloc(&out_height, sizeof(double)),
             "Helmert scalar malloc output height");
  check_cuda(cudaMalloc(&status, 1), "Helmert scalar malloc status");
  check_cuda(cudaMemcpyAsync(lon, &input.lon, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "Helmert scalar copy lon");
  check_cuda(cudaMemcpyAsync(lat, &input.lat, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "Helmert scalar copy lat");
  check_cuda(cudaMemcpyAsync(height, &input.height, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "Helmert scalar copy height");

  cugeo_proj_helmert_io_v1 io{};
  io.abi_size = sizeof(io);
  io.longitude = contiguous(lon, 1);
  io.latitude = contiguous(lat, 1);
  io.height = contiguous(height, 1);
  io.out_longitude = contiguous(out_lon, 1);
  io.out_latitude = contiguous(out_lat, 1);
  io.out_height = contiguous(out_height, 1);
  io.status = contiguous_status(status, 1);
  if (epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1) {
    check_cuda(cudaMalloc(&row_epoch, sizeof(double)),
               "Helmert scalar malloc epoch");
    check_cuda(cudaMalloc(&out_epoch, sizeof(double)),
               "Helmert scalar malloc output epoch");
    check_cuda(cudaMemcpyAsync(row_epoch, &epoch, sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "Helmert scalar copy epoch");
    io.epoch = contiguous(row_epoch, 1);
    io.out_epoch = contiguous(out_epoch, 1);
  }
  cudaEvent_t completion = nullptr;
  check_cuda(cudaEventCreateWithFlags(&completion, cudaEventDisableTiming),
             "create Helmert completion event");
  check(cugeo_proj_helmert_enqueue_with_event_v1(
            &plan, &io, reinterpret_cast<uintptr_t>(context),
            reinterpret_cast<uintptr_t>(stream),
            reinterpret_cast<uintptr_t>(completion), fixed_q62 ? 1u : 0u,
            &error),
        error, fixed_q62 ? "enqueue fixed-Q62 Helmert with event"
                         : "enqueue native Helmert with event");
  int complete = -1;
  check(cugeo_proj_helmert_completion_query_v1(
            reinterpret_cast<uintptr_t>(completion), &complete, &error),
        error, "query Helmert completion event");
  if (complete != 0 && complete != 1)
    fail("Helmert completion query", "completion flag is not boolean");
  check(cugeo_proj_helmert_completion_wait_v1(
            reinterpret_cast<uintptr_t>(completion), &error),
        error, "wait Helmert completion event");
  complete = 0;
  check(cugeo_proj_helmert_completion_query_v1(
            reinterpret_cast<uintptr_t>(completion), &complete, &error),
        error, "query completed Helmert event");
  if (complete != 1)
    fail("Helmert completion query", "waited event is not complete");
  check_cuda(cudaEventDestroy(completion), "destroy Helmert completion event");
  if (profile == CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1 &&
      direction == CUGEO_PROJ_HELMERT_FORWARD_V1 && !fixed_q62) {
    cugeo_proj_helmert_prepared_v1* prepared = nullptr;
    cugeo_proj_helmert_workspace_v1* workspace = nullptr;
    cugeo_proj_helmert_execution_v1* execution = nullptr;
    check(cugeo_proj_helmert_prepare_cuda_v1(
              &plan, reinterpret_cast<uintptr_t>(context), &prepared, &error),
          error, "prepare opaque Helmert lifecycle");
    check(cugeo_proj_helmert_workspace_create_v1(prepared, &workspace, &error),
          error, "create opaque Helmert workspace");
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
               "begin rejected opaque Helmert capture");
    expect(CUGEO_PROJ_CAPTURE_ERROR,
           cugeo_proj_helmert_enqueue_prepared_v1(
               prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream), 0,
               &execution, &error),
           error, "reject opaque Helmert stream capture");
    if (execution != nullptr)
      fail("opaque Helmert capture rejection", "returned an execution");
    cudaGraph_t rejected_graph = nullptr;
    check_cuda(cudaStreamEndCapture(stream, &rejected_graph),
               "end rejected opaque Helmert capture");
    check_cuda(cudaGraphDestroy(rejected_graph),
               "destroy rejected opaque Helmert capture graph");
    check(cugeo_proj_helmert_enqueue_prepared_v1(
              prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream), 0,
              &execution, &error),
          error, "enqueue opaque Helmert execution");
    if (execution != workspace)
      fail("opaque Helmert execution", "execution does not alias workspace");
    cugeo_proj_helmert_execution_v1* rejected = nullptr;
    expect(CUGEO_PROJ_WORKSPACE_BUSY,
           cugeo_proj_helmert_enqueue_prepared_v1(
               prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream), 0,
               &rejected, &error),
           error, "opaque Helmert workspace remains busy");
    if (rejected != nullptr)
      fail("opaque Helmert busy enqueue", "returned an execution");
    complete = -1;
    check(cugeo_proj_helmert_execution_query_v1(execution, &complete, &error),
          error, "query opaque Helmert execution");
    if (complete != 0 && complete != 1)
      fail("opaque Helmert query", "completion flag is not boolean");
    check(cugeo_proj_helmert_execution_wait_v1(execution, &error), error,
          "wait opaque Helmert execution");
    expect(CUGEO_PROJ_WORKSPACE_BUSY,
           cugeo_proj_helmert_enqueue_prepared_v1(
               prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream), 0,
               &rejected, &error),
           error, "wait does not release opaque Helmert workspace");
    CUdevice release_device = 0;
    check_driver(cuCtxGetDevice(&release_device),
                 "get Helmert release retry device");
    CUcontext wrong_release_context = nullptr;
    check_driver(cuCtxCreate(&wrong_release_context, nullptr, CU_CTX_SCHED_AUTO,
                             release_device),
                 "create wrong Helmert release context");
    expect(CUGEO_PROJ_INVALID_ARGUMENT,
           cugeo_proj_helmert_execution_release_v1(execution, &error), error,
           "retain opaque Helmert execution after wrong-context release");
    check_driver(cuCtxSetCurrent(context),
                 "restore Helmert release retry context");
    check(cugeo_proj_helmert_execution_release_v1(execution, &error), error,
          "retry opaque Helmert execution release");
    check_driver(cuCtxDestroy(wrong_release_context),
                 "destroy wrong Helmert release context");
    execution = nullptr;
    check(cugeo_proj_helmert_enqueue_prepared_v1(
              prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream), 1,
              &execution, &error),
          error, "reuse opaque Helmert workspace with fixed-Q62 selection");
    check(cugeo_proj_helmert_execution_release_v1(execution, &error), error,
          "release fixed-Q62 opaque Helmert execution");
    check(cugeo_proj_helmert_workspace_release_v1(workspace, &error), error,
          "release opaque Helmert workspace");
    cugeo_proj_helmert_prepared_release_v1(prepared);
  }
  Geographic3 got{};
  uint8_t got_status = 255;
  check_cuda(cudaMemcpy(&got.lon, out_lon, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read Helmert scalar lon");
  check_cuda(cudaMemcpy(&got.lat, out_lat, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read Helmert scalar lat");
  check_cuda(cudaMemcpy(&got.height, out_height, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read Helmert scalar height");
  check_cuda(cudaMemcpy(&got_status, status, 1, cudaMemcpyDeviceToHost),
             "read Helmert scalar status");
  if (got_status != CUGEO_PROJ_ROW_OK ||
      geographic_error_metres(got.lon, got.lat, expected.lon, expected.lat) >
          kToleranceMetres ||
      std::abs(got.height - expected.height) > kToleranceMetres) {
    std::fprintf(stderr,
                 "Helmert scalar profile %u direction %u mode %u: got "
                 "%.17g %.17g %.17g status %u; expected %.17g %.17g %.17g\n",
                 profile, direction, epoch_mode, got.lon, got.lat, got.height,
                 static_cast<unsigned>(got_status), expected.lon, expected.lat,
                 expected.height);
    std::exit(1);
  }
  if (out_epoch != nullptr) {
    double got_epoch = 0.0;
    check_cuda(cudaMemcpy(&got_epoch, out_epoch, sizeof(double),
                          cudaMemcpyDeviceToHost),
               "read Helmert scalar epoch");
    if (got_epoch != epoch) fail("per-row epoch", "epoch was not preserved");
  }
  cudaFree(lon);
  cudaFree(lat);
  cudaFree(height);
  cudaFree(row_epoch);
  cudaFree(out_lon);
  cudaFree(out_lat);
  cudaFree(out_height);
  cudaFree(out_epoch);
  cudaFree(status);
}

void run_helmert_domain_status(uint32_t profile, uint32_t direction,
                               Geographic3 input, uint8_t expected_status,
                               CUcontext context, cudaStream_t stream,
                               bool fixed_q62,
                               uint32_t epoch_mode = CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1,
                               double epoch = 2025.0) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  auto plan = helmert_plan(profile, direction, epoch_mode, epoch, &error);
  double *values = nullptr, *outputs = nullptr, *row_epoch = nullptr,
         *out_epoch = nullptr;
  uint8_t* status = nullptr;
  check_cuda(cudaMalloc(&values, 3 * sizeof(double)), "malloc domain inputs");
  check_cuda(cudaMalloc(&outputs, 3 * sizeof(double)), "malloc domain outputs");
  check_cuda(cudaMalloc(&status, 1), "malloc domain status");
  const double host[] = {input.lon, input.lat, input.height};
  check_cuda(cudaMemcpyAsync(values, host, sizeof(host), cudaMemcpyHostToDevice,
                             stream),
             "copy domain inputs");
  cugeo_proj_helmert_io_v1 io{};
  io.abi_size = sizeof(io);
  io.longitude = buffer(values, 3 * sizeof(double), 0, sizeof(double), 1);
  io.latitude = buffer(values, 3 * sizeof(double), sizeof(double),
                       sizeof(double), 1);
  io.height = buffer(values, 3 * sizeof(double), 2 * sizeof(double),
                     sizeof(double), 1);
  io.out_longitude = buffer(outputs, 3 * sizeof(double), 0, sizeof(double), 1);
  io.out_latitude = buffer(outputs, 3 * sizeof(double), sizeof(double),
                           sizeof(double), 1);
  io.out_height = buffer(outputs, 3 * sizeof(double), 2 * sizeof(double),
                         sizeof(double), 1);
  if (epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1) {
    check_cuda(cudaMalloc(&row_epoch, sizeof(double)), "malloc domain epoch");
    check_cuda(cudaMalloc(&out_epoch, sizeof(double)),
               "malloc domain output epoch");
    check_cuda(cudaMemcpyAsync(row_epoch, &epoch, sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "copy domain epoch");
    io.epoch = contiguous(row_epoch, 1);
    io.out_epoch = contiguous(out_epoch, 1);
  }
  io.status = contiguous_status(status, 1);
  check(fixed_q62 ? cugeo_proj_helmert_enqueue_fixed_q62_v1(
                        &plan, &io, reinterpret_cast<uintptr_t>(context),
                        reinterpret_cast<uintptr_t>(stream), &error)
                  : cugeo_proj_helmert_enqueue_v1(
                        &plan, &io, reinterpret_cast<uintptr_t>(context),
                        reinterpret_cast<uintptr_t>(stream), &error),
        error, "enqueue Helmert domain row");
  check_cuda(cudaStreamSynchronize(stream), "wait Helmert domain row");
  uint8_t got_status = 255;
  double got[3];
  check_cuda(cudaMemcpy(&got_status, status, 1, cudaMemcpyDeviceToHost),
             "read Helmert domain status");
  check_cuda(cudaMemcpy(got, outputs, sizeof(got), cudaMemcpyDeviceToHost),
             "read Helmert domain outputs");
  if (got_status != expected_status)
    fail("Helmert domain status", "unexpected row classification");
  if (expected_status == CUGEO_PROJ_ROW_OK) {
    if (!std::isfinite(got[0]) || !std::isfinite(got[1]) ||
        !std::isfinite(got[2]))
      fail("Helmert domain output", "accepted row is not finite");
  } else if (!std::isnan(got[0]) || !std::isnan(got[1]) ||
             !std::isnan(got[2])) {
    fail("Helmert domain output", "rejected row is not all NaN");
  }
  cudaFree(values);
  cudaFree(outputs);
  cudaFree(row_epoch);
  cudaFree(out_epoch);
  cudaFree(status);
}

void run_all_helmert_profiles(CUcontext context, cudaStream_t stream) {
  const Geographic3 qatar{51.2, 25.3, 10.0};
  const Geographic3 qatar_forward{51.199226413203796, 25.30069797797885,
                                  -18.5735289035365};
  const Geographic3 qatar_inverse{51.20000000148341, 25.299999998941164,
                                  10.000153550878167};
  const Geographic3 gda{151.0, -33.0, 50.0};
  const Geographic3 gda_forward{151.0000055741531, -32.99998729125157,
                                49.9041203064844};
  const Geographic3 gda_inverse{150.9999999999974, -32.99999999999919,
                                50.000000389292836};
  const Geographic3 itrf{10.0, 45.0, 100.0};
  const Geographic3 itrf_2025{9.999999979792811, 45.000000006481194,
                              99.99527807533741};
  const Geographic3 itrf_2025_inverse{10.000000000000002, 45.0, 100.0};
  const Geographic3 itrf_1990{9.999999979792813, 44.99999998400979,
                              99.99948913324624};
  const Geographic3 itrf_1990_inverse{10.0, 45.00000000000001,
                                      99.99999999813735};
  const Geographic3 nad{-100.0, 40.0, 20.0};
  const Geographic3 nad_2025{-99.99998562244637, 39.99999437908557,
                             20.948279302567244};
  const Geographic3 nad_2025_inverse{-100.0000000000006, 39.99999999999993,
                                     20.000000129453838};
  const Geographic3 nad_1990{-99.99999243376865, 39.9999928989157,
                             20.98385975882411};
  const Geographic3 nad_1990_inverse{-99.99999999999973, 40.0000000000002,
                                     20.00000014156103};

  run_helmert_scalar(CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1,
                     CUGEO_PROJ_HELMERT_FORWARD_V1, CUGEO_PROJ_HELMERT_STATIC_V1,
                     0.0, qatar, qatar_forward, context, stream);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1,
                     CUGEO_PROJ_HELMERT_INVERSE_V1, CUGEO_PROJ_HELMERT_STATIC_V1,
                     0.0, qatar_forward, qatar_inverse, context, stream);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1,
                     CUGEO_PROJ_HELMERT_FORWARD_V1, CUGEO_PROJ_HELMERT_STATIC_V1,
                     0.0, gda, gda_forward, context, stream);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1,
                     CUGEO_PROJ_HELMERT_INVERSE_V1, CUGEO_PROJ_HELMERT_STATIC_V1,
                     0.0, gda_forward, gda_inverse, context, stream);

  for (uint32_t mode : {CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1,
                        CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1}) {
    run_helmert_scalar(CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
                       CUGEO_PROJ_HELMERT_FORWARD_V1, mode, 2025.0, itrf,
                       itrf_2025, context, stream);
    run_helmert_scalar(CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
                       CUGEO_PROJ_HELMERT_INVERSE_V1, mode, 2025.0, itrf_2025,
                       itrf_2025_inverse, context, stream);
    run_helmert_scalar(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_FORWARD_V1, mode, 2025.0, nad, nad_2025, context,
        stream);
    run_helmert_scalar(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_INVERSE_V1, mode, 2025.0, nad_2025,
        nad_2025_inverse, context, stream);
  }
  run_helmert_scalar(CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
                     CUGEO_PROJ_HELMERT_FORWARD_V1,
                     CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1, 1990.0, itrf,
                     itrf_1990, context, stream);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
                     CUGEO_PROJ_HELMERT_INVERSE_V1,
                     CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1, 1990.0, itrf_1990,
                     itrf_1990_inverse, context, stream);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
                     CUGEO_PROJ_HELMERT_FORWARD_V1,
                     CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1, 1990.0, nad, nad_1990,
                     context, stream);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
                     CUGEO_PROJ_HELMERT_INVERSE_V1,
                     CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1, 1990.0, nad_1990,
                     nad_1990_inverse, context, stream);
  // The separately named challenger remains explicit and must satisfy the same
  // public one-micrometre contract for a registered profile.
  run_helmert_scalar(CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1,
                     CUGEO_PROJ_HELMERT_FORWARD_V1, CUGEO_PROJ_HELMERT_STATIC_V1,
                     0.0, qatar, qatar_forward, context, stream, true);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1,
                     CUGEO_PROJ_HELMERT_INVERSE_V1, CUGEO_PROJ_HELMERT_STATIC_V1,
                     0.0, qatar_forward, qatar_inverse, context, stream, true);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1,
                     CUGEO_PROJ_HELMERT_FORWARD_V1, CUGEO_PROJ_HELMERT_STATIC_V1,
                     0.0, gda, gda_forward, context, stream, true);
  run_helmert_scalar(CUGEO_PROJ_HELMERT_GDA94_TO_GDA2020_EPSG_8048_V1,
                     CUGEO_PROJ_HELMERT_INVERSE_V1, CUGEO_PROJ_HELMERT_STATIC_V1,
                     0.0, gda_forward, gda_inverse, context, stream, true);
  for (uint32_t mode : {CUGEO_PROJ_HELMERT_PLAN_EPOCH_V1,
                        CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1}) {
    run_helmert_scalar(CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
                       CUGEO_PROJ_HELMERT_FORWARD_V1, mode, 2025.0, itrf,
                       itrf_2025, context, stream, true);
    run_helmert_scalar(CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
                       CUGEO_PROJ_HELMERT_INVERSE_V1, mode, 2025.0, itrf_2025,
                       itrf_2025_inverse, context, stream, true);
    run_helmert_scalar(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_FORWARD_V1, mode, 2025.0, nad, nad_2025, context,
        stream, true);
    run_helmert_scalar(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_INVERSE_V1, mode, 2025.0, nad_2025,
        nad_2025_inverse, context, stream, true);
  }

  cugeo_proj_error domain_error{sizeof(cugeo_proj_error), 0, {0}};
  auto qatar_inverse_plan = helmert_plan(
      CUGEO_PROJ_HELMERT_QND95_TO_WGS84_EPSG_1840_V1,
      CUGEO_PROJ_HELMERT_INVERSE_V1, CUGEO_PROJ_HELMERT_STATIC_V1, 0.0,
      &domain_error);
  if (qatar_inverse_plan.longitude_min_degrees != 50.689 ||
      qatar_inverse_plan.latitude_max_degrees != 26.2008 ||
      qatar_inverse_plan.height_min_metres != -200031.0)
    fail("Helmert inverse domain", "Qatar target envelope is not selected");

  for (bool fixed_q62 : {false, true}) {
    run_helmert_domain_status(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_FORWARD_V1, {-192.35, 40.0, 0.0}, CUGEO_PROJ_ROW_OK,
        context, stream, fixed_q62);
    run_helmert_domain_status(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_FORWARD_V1, {167.65, 40.0, 0.0}, CUGEO_PROJ_ROW_OK,
        context, stream, fixed_q62);
    run_helmert_domain_status(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_FORWARD_V1, {0.0, 40.0, 0.0},
        CUGEO_PROJ_ROW_OUT_OF_DOMAIN, context, stream, fixed_q62);
    run_helmert_domain_status(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_INVERSE_V1, {167.649, 40.0, 0.0}, CUGEO_PROJ_ROW_OK,
        context, stream, fixed_q62);
    run_helmert_domain_status(
        CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
        CUGEO_PROJ_HELMERT_INVERSE_V1, {-192.35, 40.0, 0.0},
        CUGEO_PROJ_ROW_OUT_OF_DOMAIN, context, stream, fixed_q62);
    const double positive_subnormal = std::nextafter(0.0, 1.0);
    const double negative_subnormal = std::nextafter(0.0, -1.0);
    for (double subnormal : {positive_subnormal, negative_subnormal}) {
      run_helmert_domain_status(
          CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
          CUGEO_PROJ_HELMERT_FORWARD_V1, {subnormal, 45.0, 0.0},
          CUGEO_PROJ_ROW_OK, context, stream, fixed_q62);
      run_helmert_domain_status(
          CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
          CUGEO_PROJ_HELMERT_FORWARD_V1, {10.0, subnormal, 0.0},
          CUGEO_PROJ_ROW_OK, context, stream, fixed_q62);
      run_helmert_domain_status(
          CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
          CUGEO_PROJ_HELMERT_FORWARD_V1, {10.0, 45.0, subnormal},
          CUGEO_PROJ_ROW_OK, context, stream, fixed_q62);
      run_helmert_domain_status(
          CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
          CUGEO_PROJ_HELMERT_FORWARD_V1, {10.0, 45.0, 0.0},
          CUGEO_PROJ_ROW_OUT_OF_DOMAIN, context, stream, fixed_q62,
          CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1, subnormal);
      run_helmert_domain_status(
          CUGEO_PROJ_HELMERT_ITRF2014_TO_NAD83_2011_EPSG_8970_V1,
          CUGEO_PROJ_HELMERT_FORWARD_V1, {subnormal, 40.0, 0.0},
          CUGEO_PROJ_ROW_OUT_OF_DOMAIN, context, stream, fixed_q62);
    }
  }
}

struct HelmertRow {
  double lon;
  double lat;
  double height;
  double epoch;
};

void run_helmert_rows_and_layouts(CUdevice device, CUcontext context,
                                  cudaStream_t stream) {
  constexpr size_t n = 5;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  HelmertRow input[n] = {{10.0, 45.0, 100.0, 2025.0},
                         {nan, 45.0, 100.0, 2025.0},
                         {181.0, 45.0, 100.0, 2025.0},
                         {10.0, 45.0, 100.0, 2300.0},
                         {10.0, 45.0, 100.0, 2025.0}};
  HelmertRow *device_input = nullptr, *device_output = nullptr;
  StatusSlot* device_status = nullptr;
  uint8_t *device_input_validity = nullptr, *device_output_validity = nullptr;
  check_cuda(cudaMalloc(&device_input, sizeof(input)), "malloc Helmert AoS input");
  check_cuda(cudaMalloc(&device_output, sizeof(input)),
             "malloc Helmert AoS output");
  check_cuda(cudaMalloc(&device_status, n * sizeof(StatusSlot)),
             "malloc Helmert strided status");
  check_cuda(cudaMalloc(&device_input_validity, 1),
             "malloc Helmert input validity");
  check_cuda(cudaMalloc(&device_output_validity, 4),
             "malloc Helmert output validity");
  check_cuda(cudaMemsetAsync(device_output_validity, 0, 4, stream),
             "clear Helmert output validity words");
  const uint8_t input_validity = 0x78;  // bit offset 3: rows 0..3 valid.
  const uint8_t output_seed = 0x07;
  check_cuda(cudaMemcpyAsync(device_input, input, sizeof(input),
                             cudaMemcpyHostToDevice, stream),
             "copy Helmert AoS input");
  check_cuda(cudaMemsetAsync(device_output, 0xa5, sizeof(input), stream),
             "seed Helmert AoS output");
  check_cuda(cudaMemsetAsync(device_status, 0xa5, n * sizeof(StatusSlot), stream),
             "seed Helmert statuses");
  check_cuda(cudaMemcpyAsync(device_input_validity, &input_validity, 1,
                             cudaMemcpyHostToDevice, stream),
             "copy Helmert input validity");
  check_cuda(cudaMemcpyAsync(device_output_validity, &output_seed, 1,
                             cudaMemcpyHostToDevice, stream),
             "seed Helmert output validity");
  cugeo_proj_bitmap in_bitmap{sizeof(cugeo_proj_bitmap), 0, device_input_validity, 1,
                           3, n};
  cugeo_proj_bitmap out_bitmap{sizeof(cugeo_proj_bitmap), 0,
                            device_output_validity, 4, 3, n};
  cugeo_proj_helmert_io_v1 io{};
  io.abi_size = sizeof(io);
  io.longitude = buffer(device_input, sizeof(input), offsetof(HelmertRow, lon),
                        sizeof(HelmertRow), n);
  io.latitude = buffer(device_input, sizeof(input), offsetof(HelmertRow, lat),
                       sizeof(HelmertRow), n);
  io.height = buffer(device_input, sizeof(input), offsetof(HelmertRow, height),
                     sizeof(HelmertRow), n);
  io.epoch = buffer(device_input, sizeof(input), offsetof(HelmertRow, epoch),
                    sizeof(HelmertRow), n);
  io.out_longitude =
      buffer(device_output, sizeof(input), offsetof(HelmertRow, lon),
             sizeof(HelmertRow), n);
  io.out_latitude =
      buffer(device_output, sizeof(input), offsetof(HelmertRow, lat),
             sizeof(HelmertRow), n);
  io.out_height =
      buffer(device_output, sizeof(input), offsetof(HelmertRow, height),
             sizeof(HelmertRow), n);
  io.out_epoch =
      buffer(device_output, sizeof(input), offsetof(HelmertRow, epoch),
             sizeof(HelmertRow), n);
  io.input_validity = in_bitmap;
  io.output_validity = out_bitmap;
  io.status = statuses(reinterpret_cast<uint8_t*>(device_status),
                       n * sizeof(StatusSlot), offsetof(StatusSlot, value),
                       sizeof(StatusSlot), n);
  io.has_input_validity = 1;
  io.has_output_validity = 1;
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  auto plan = helmert_plan(
      CUGEO_PROJ_HELMERT_ITRF2008_TO_ITRF2014_EPSG_7790_V1,
      CUGEO_PROJ_HELMERT_FORWARD_V1, CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1, 2025.0,
      &error);
  cugeo_proj_error invalid_error{0, 91, {0}};
  invalid_error.message[0] = 'x';
  if (cugeo_proj_helmert_enqueue_with_event_v1(
          &plan, &io, reinterpret_cast<uintptr_t>(context),
          reinterpret_cast<uintptr_t>(stream), 0, 0, &invalid_error) !=
          CUGEO_PROJ_INVALID_ARGUMENT ||
      invalid_error.code != 91 || invalid_error.message[0] != 'x')
    fail("Helmert error ABI", "invalid error storage was modified");
  int invalid_complete = 73;
  if (cugeo_proj_helmert_completion_query_v1(0, &invalid_complete,
                                           &invalid_error) !=
          CUGEO_PROJ_INVALID_ARGUMENT ||
      invalid_complete != 73 || invalid_error.code != 91 ||
      invalid_error.message[0] != 'x')
    fail("Helmert query error ABI",
         "query did not reject error ABI first or modified caller storage");
  if (cugeo_proj_helmert_completion_wait_v1(0, &invalid_error) !=
          CUGEO_PROJ_INVALID_ARGUMENT ||
      invalid_error.code != 91 || invalid_error.message[0] != 'x')
    fail("Helmert wait error ABI",
         "wait did not reject error ABI first or modified caller storage");
  check(cugeo_proj_helmert_enqueue_v1(&plan, &io,
                                    reinterpret_cast<uintptr_t>(context),
                                    reinterpret_cast<uintptr_t>(stream), &error),
        error, "enqueue Helmert strided AoS semantics");
  check_cuda(cudaStreamSynchronize(stream), "wait Helmert AoS semantics");
  HelmertRow output[n];
  StatusSlot status[n];
  uint8_t got_validity = 0;
  check_cuda(cudaMemcpy(output, device_output, sizeof(output),
                        cudaMemcpyDeviceToHost),
             "read Helmert AoS output");
  check_cuda(cudaMemcpy(status, device_status, sizeof(status),
                        cudaMemcpyDeviceToHost),
             "read Helmert statuses");
  check_cuda(cudaMemcpy(&got_validity, device_output_validity, 1,
                        cudaMemcpyDeviceToHost),
             "read Helmert validity");
  const uint8_t expected_status[n] = {
      CUGEO_PROJ_ROW_OK, CUGEO_PROJ_ROW_INVALID_INPUT, CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
      CUGEO_PROJ_ROW_OUT_OF_DOMAIN, CUGEO_PROJ_ROW_NULL_INPUT};
  for (size_t row = 0; row < n; ++row) {
    if (status[row].value != expected_status[row])
      fail("Helmert row status", "unexpected status");
    for (uint8_t guard : status[row].guard)
      if (guard != 0xa5) fail("Helmert strided status", "guard was changed");
    if (row != 0 && (!std::isnan(output[row].lon) ||
                     !std::isnan(output[row].lat) ||
                     !std::isnan(output[row].height) ||
                     !std::isnan(output[row].epoch)))
      fail("Helmert failed row", "failed outputs were not all quiet NaNs");
  }
  if (got_validity != 0x7f)
    fail("Helmert output validity", "bitmap or guard bits differ");
  cugeo_proj_helmert_io_v1 unpadded = io;
  unpadded.output_validity.extent_bytes = 1;
  if (cugeo_proj_helmert_enqueue_v1(&plan, &unpadded,
                                 reinterpret_cast<uintptr_t>(context),
                                 reinterpret_cast<uintptr_t>(stream),
                                 &error) != CUGEO_PROJ_BUFFER_ERROR)
    fail("Helmert unpadded output validity",
         "a partial byte without its aligned word was accepted");

  // Exact all-field in-place is accepted and consumes the complete row before
  // any output is written.
  HelmertRow inplace{10.0, 45.0, 100.0, 2025.0};
  check_cuda(cudaMemcpyAsync(device_input, &inplace, sizeof(inplace),
                             cudaMemcpyHostToDevice, stream),
             "seed Helmert in-place row");
  io.longitude.count = io.latitude.count = io.height.count = io.epoch.count = 1;
  io.out_longitude = io.longitude;
  io.out_latitude = io.latitude;
  io.out_height = io.height;
  io.out_epoch = io.epoch;
  io.status.count = 1;
  io.input_validity = {};
  io.output_validity = {};
  io.has_input_validity = io.has_output_validity = 0;
  check(cugeo_proj_helmert_enqueue_v1(&plan, &io,
                                    reinterpret_cast<uintptr_t>(context),
                                    reinterpret_cast<uintptr_t>(stream), &error),
        error, "enqueue Helmert exact in-place");
  check_cuda(cudaStreamSynchronize(stream), "wait Helmert exact in-place");
  check_cuda(cudaMemcpy(&inplace, device_input, sizeof(inplace),
                        cudaMemcpyDeviceToHost),
             "read Helmert exact in-place");
  if (geographic_error_metres(inplace.lon, inplace.lat, 9.999999979792811,
                              45.000000006481194) > kToleranceMetres ||
      std::abs(inplace.height - 99.99527807533741) > kToleranceMetres ||
      inplace.epoch != 2025.0)
    fail("Helmert exact in-place", "unexpected numerical result");

  // Mixed exact in-place and cross-field aliases are both rejected before a
  // launch. Restore the separate output descriptor first.
  io.out_longitude = io.longitude;
  io.out_latitude =
      buffer(device_output, sizeof(input), offsetof(HelmertRow, lat),
             sizeof(HelmertRow), 1);
  io.out_height =
      buffer(device_output, sizeof(input), offsetof(HelmertRow, height),
             sizeof(HelmertRow), 1);
  io.out_epoch =
      buffer(device_output, sizeof(input), offsetof(HelmertRow, epoch),
             sizeof(HelmertRow), 1);
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_helmert_enqueue_v1(&plan, &io,
                                    reinterpret_cast<uintptr_t>(context),
                                    reinterpret_cast<uintptr_t>(stream), &error),
         error, "reject Helmert partial in-place");
  io.out_longitude = io.latitude;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_helmert_enqueue_v1(&plan, &io,
                                    reinterpret_cast<uintptr_t>(context),
                                    reinterpret_cast<uintptr_t>(stream), &error),
         error, "reject Helmert cross-field overlap");

  // The zero-row descriptor permits null storage and does not launch.
  cugeo_proj_helmert_io_v1 empty{};
  empty.abi_size = sizeof(empty);
  empty.longitude = empty.latitude = empty.height =
      buffer(nullptr, 0, 0, sizeof(double), 0);
  empty.out_longitude = empty.out_latitude = empty.out_height =
      buffer(nullptr, 0, 0, sizeof(double), 0);
  empty.epoch = empty.out_epoch = buffer(nullptr, 0, 0, sizeof(double), 0);
  empty.status = statuses(nullptr, 0, 0, 1, 0);
  check(cugeo_proj_helmert_enqueue_v1(&plan, &empty,
                                    reinterpret_cast<uintptr_t>(context),
                                    reinterpret_cast<uintptr_t>(stream), &error),
        error, "enqueue Helmert zero rows");

  // A device allocation and stream from another CUDA context are rejected.
  CUcontext secondary = nullptr;
  check_driver(cuCtxCreate(&secondary, nullptr, CU_CTX_SCHED_AUTO, device),
               "create Helmert secondary context");
  double* foreign = nullptr;
  cudaStream_t foreign_stream = nullptr;
  cudaEvent_t foreign_event = nullptr;
  check_cuda(cudaMalloc(&foreign, sizeof(double)),
             "malloc Helmert foreign pointer");
  check_cuda(cudaStreamCreateWithFlags(&foreign_stream, cudaStreamNonBlocking),
             "create Helmert foreign stream");
  check_cuda(cudaEventCreateWithFlags(&foreign_event, cudaEventDisableTiming),
             "create Helmert foreign completion event");
  check_driver(cuCtxSetCurrent(context), "restore Helmert primary context");
  auto wrong_pointer = empty;
  wrong_pointer.longitude = contiguous(foreign, 1);
  wrong_pointer.latitude = io.latitude;
  wrong_pointer.height = io.height;
  wrong_pointer.epoch = io.epoch;
  wrong_pointer.out_longitude =
      buffer(device_output, sizeof(input), offsetof(HelmertRow, lon),
             sizeof(HelmertRow), 1);
  wrong_pointer.out_latitude = io.out_latitude;
  wrong_pointer.out_height = io.out_height;
  wrong_pointer.out_epoch = io.out_epoch;
  wrong_pointer.status = io.status;
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_helmert_enqueue_v1(&plan, &wrong_pointer,
                                    reinterpret_cast<uintptr_t>(context),
                                    reinterpret_cast<uintptr_t>(stream), &error),
         error, "reject Helmert foreign pointer");
  auto valid_separate = wrong_pointer;
  valid_separate.longitude = io.longitude;
  if (cuda_api_error_probe("Helmert enqueue after an inherited launch error")) {
    helmert_launch_error_probe<<<1, 2048>>>();
    const cudaError_t inherited = cudaPeekAtLastError();
    if (inherited == cudaSuccess)
      fail("Helmert inherited launch error", "probe launch unexpectedly succeeded");
    expect(CUGEO_PROJ_CUDA_ERROR,
           cugeo_proj_helmert_enqueue_v1(
               &plan, &valid_separate, reinterpret_cast<uintptr_t>(context),
               reinterpret_cast<uintptr_t>(stream), &error),
           error, "classify inherited Helmert launch error");
    if (std::strstr(error.message, "pre-existing CUDA runtime error") == nullptr ||
        cudaPeekAtLastError() != inherited)
      fail("Helmert inherited launch error",
           "preflight changed or misclassified the inherited error");
    if (cudaGetLastError() != inherited)
      fail("Helmert inherited launch error", "external cleanup changed the error");
  }
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_helmert_enqueue_v1(
             &plan, &valid_separate, reinterpret_cast<uintptr_t>(context),
             reinterpret_cast<uintptr_t>(foreign_stream), &error),
         error, "reject Helmert foreign stream");
  // Recording the foreign-context event fails after the primary-context
  // kernels may have launched.  The API must settle that stream before the
  // error returns, making immediate descriptor release of borrowed storage safe.
  if (cuda_api_error_probe("Helmert completion event from another context")) {
    expect(CUGEO_PROJ_CUDA_ERROR,
           cugeo_proj_helmert_enqueue_with_event_v1(
               &plan, &valid_separate, reinterpret_cast<uintptr_t>(context),
               reinterpret_cast<uintptr_t>(stream),
               reinterpret_cast<uintptr_t>(foreign_event), 0, &error),
           error, "settle Helmert launch after completion event failure");
    if (cudaPeekAtLastError() != cudaSuccess)
      fail("Helmert completion event failure",
           "owned event error poisoned the next enqueue");
  }
  check_driver(cuCtxSetCurrent(secondary), "select Helmert secondary context");
  check_cuda(cudaEventDestroy(foreign_event),
             "destroy Helmert foreign completion event");
  check_cuda(cudaStreamDestroy(foreign_stream),
             "destroy Helmert foreign stream");
  check_cuda(cudaFree(foreign), "free Helmert foreign pointer");
  check_driver(cuCtxDestroy(secondary), "destroy Helmert secondary context");
  check_driver(cuCtxSetCurrent(context), "restore Helmert context after destroy");

  // The low-level launch contains no allocation or host synchronization and is
  // directly capturable. Replaying the graph reuses caller-owned descriptors.
  check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
             "begin Helmert graph capture");
  check(cugeo_proj_helmert_enqueue_v1(&plan, &valid_separate,
                                    reinterpret_cast<uintptr_t>(context),
                                    reinterpret_cast<uintptr_t>(stream), &error),
        error, "capture Helmert enqueue");
  cudaGraph_t helmert_graph = nullptr;
  check_cuda(cudaStreamEndCapture(stream, &helmert_graph),
             "end Helmert graph capture");
  cudaGraphExec_t helmert_graph_execution = nullptr;
  check_cuda(cudaGraphInstantiate(&helmert_graph_execution, helmert_graph, 0),
             "instantiate Helmert graph");
  check_cuda(cudaGraphLaunch(helmert_graph_execution, stream),
             "launch Helmert graph 1");
  check_cuda(cudaGraphLaunch(helmert_graph_execution, stream),
             "launch Helmert graph 2");
  check_cuda(cudaStreamSynchronize(stream), "wait Helmert graph replay");
  check_cuda(cudaGraphExecDestroy(helmert_graph_execution),
             "destroy Helmert graph execution");
  check_cuda(cudaGraphDestroy(helmert_graph), "destroy Helmert graph");

  cudaFree(device_input);
  cudaFree(device_output);
  cudaFree(device_status);
  cudaFree(device_input_validity);
  cudaFree(device_output_validity);
}

}  // namespace

int main() {
  const FailureScope scope("Helmert/frame");
  CUdevice device;
  CUcontext context;
  if (!cugeo_proj_test::open_primary_context(&device, &context)) return 77;
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create Helmert/frame non-default stream");

  run_all_helmert_profiles(context, stream);
  run_helmert_rows_and_layouts(device, context, stream);

  check_cuda(cudaStreamDestroy(stream),
             "destroy Helmert/frame non-default stream");
  check_driver(cuDevicePrimaryCtxRelease(device), "release primary context");
  std::puts(
      "PASS: native Helmert profiles, epoch modes, directions, row semantics, "
      "AoS/in-place/overlap, zero rows, streams, contexts, and graph replay");
  return 0;
}
