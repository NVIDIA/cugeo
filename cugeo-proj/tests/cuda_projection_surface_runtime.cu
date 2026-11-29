// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Every grouped projection profile in both directions against the PROJ host
// oracle: strided AoS, exact in-place and contiguous layouts, nullable rows,
// zero rows, graph replay and concurrent workspaces.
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

Result run_contiguous_without_validity(const Profile& profile,
                                       cugeo_proj_plan* plan, const Rows& rows,
                                       CUcontext context,
                                       cudaStream_t stream,
                                       cugeo_proj_error* error) {
  Result result{};
  double *device_x = nullptr, *device_y = nullptr;
  double *device_out_x = nullptr, *device_out_y = nullptr;
  uint8_t* device_status = nullptr;
  check_cuda(cudaMalloc(&device_x, sizeof(rows.x)),
             "cudaMalloc contiguous input x");
  check_cuda(cudaMalloc(&device_y, sizeof(rows.y)),
             "cudaMalloc contiguous input y");
  check_cuda(cudaMalloc(&device_out_x, sizeof(result.x)),
             "cudaMalloc contiguous output x");
  check_cuda(cudaMalloc(&device_out_y, sizeof(result.y)),
             "cudaMalloc contiguous output y");
  check_cuda(cudaMalloc(&device_status, sizeof(result.status)),
             "cudaMalloc contiguous status");
  check_cuda(cudaMemcpyAsync(device_x, rows.x.data(), sizeof(rows.x),
                             cudaMemcpyHostToDevice, stream),
             "copy contiguous input x");
  check_cuda(cudaMemcpyAsync(device_y, rows.y.data(), sizeof(rows.y),
                             cudaMemcpyHostToDevice, stream),
             "copy contiguous input y");

  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, error),
        *error, "prepare contiguous plan");
  check(cugeo_proj_workspace_create_for_count(prepared, kRows, 0, 0, nullptr,  &workspace, error),
        *error, "create contiguous workspace");
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = buffer(device_x, sizeof(rows.x), 0, sizeof(double), kRows);
  io.y = buffer(device_y, sizeof(rows.y), 0, sizeof(double), kRows);
  io.out_x = buffer(device_out_x, sizeof(result.x), 0, sizeof(double), kRows);
  io.out_y = buffer(device_out_y, sizeof(result.y), 0, sizeof(double), kRows);
  io.status = statuses(device_status, sizeof(result.status), 0, 1, kRows);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution,
                        error),
        *error, "enqueue contiguous plan");
  check(cugeo_proj_execution_wait(execution, error), *error,
        "wait contiguous plan");
  cugeo_proj_execution_release(execution);
  check_cuda(cudaMemcpy(result.x.data(), device_out_x, sizeof(result.x),
                        cudaMemcpyDeviceToHost),
             "read contiguous output x");
  check_cuda(cudaMemcpy(result.y.data(), device_out_y, sizeof(result.y),
                        cudaMemcpyDeviceToHost),
             "read contiguous output y");
  check_cuda(cudaMemcpy(result.status.data(), device_status,
                        sizeof(result.status), cudaMemcpyDeviceToHost),
             "read contiguous status");
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  check_cuda(cudaFree(device_x), "cudaFree contiguous input x");
  check_cuda(cudaFree(device_y), "cudaFree contiguous input y");
  check_cuda(cudaFree(device_out_x), "cudaFree contiguous output x");
  check_cuda(cudaFree(device_out_y), "cudaFree contiguous output y");
  check_cuda(cudaFree(device_status), "cudaFree contiguous status");
  return result;
}

bool has_explicit_profile_variant(const Profile& profile) {
  constexpr const char* kProfiles[] = {
      "aea-ellipsoidal-north", "aea-niwa-signed-cone", "cea-ellipsoidal",
      "laea-oblique",          "aeqd-equatorial",       "aeqd-oblique",
      "aeqd-north-polar",     "aeqd-south-polar",      "mollweide",
      "omerc-a",              "omerc-b",                "krovak",
      "krovak-north",         "sterea-wgs84",           "sterea-bessel",
  };
  for (const char* name : kProfiles) {
    if (std::strcmp(profile.name, name) == 0) return true;
  }
  return false;
}

void require_layout_equivalence(const Profile& profile,
                                const Result& contiguous,
                                const Result& descriptor,
                                const Rows& rows, bool inverse) {
  if (!has_explicit_profile_variant(profile)) return;
  for (size_t row = 0; row < kRows; ++row) {
    const bool input_valid =
        ((rows.validity >> (kValidityBitOffset + row)) & 1u) != 0;
    if (!input_valid) continue;
    if (contiguous.status[row] != descriptor.status[row])
      fail("explicit profile layout equivalence",
           "contiguous and descriptor statuses differ");
    if (contiguous.status[row] == CUGEO_PROJ_ROW_OK) {
      if (std::memcmp(&contiguous.x[row], &descriptor.x[row],
                      sizeof(double)) != 0 ||
          std::memcmp(&contiguous.y[row], &descriptor.y[row],
                      sizeof(double)) != 0)
        fail("explicit profile layout equivalence",
             inverse ? "inverse coordinates differ by layout"
                     : "forward coordinates differ by layout");
    } else if (!std::isnan(contiguous.x[row]) ||
               !std::isnan(contiguous.y[row]) ||
               !std::isnan(descriptor.x[row]) ||
               !std::isnan(descriptor.y[row])) {
      fail("explicit profile layout equivalence",
           "failed row does not contain NaNs in both layouts");
    }
  }
}

void run_zero(const Profile& profile, cugeo_proj_plan* plan, CUcontext context,
              cudaStream_t stream, cugeo_proj_error* error) {
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, error),
        *error, "prepare zero-row plan");
  check(cugeo_proj_workspace_create(prepared, 0, 0, nullptr,  &workspace, error), *error,
        "create zero-row workspace");
  cugeo_proj_transform_io io{};
  io.abi_size = sizeof(io);
  io.x = buffer(nullptr, 0, 0, sizeof(double), 0);
  io.y = buffer(nullptr, 0, 0, sizeof(double), 0);
  io.out_x = buffer(nullptr, 0, 0, sizeof(double), 0);
  io.out_y = buffer(nullptr, 0, 0, sizeof(double), 0);
  io.status = statuses(nullptr, 0, 0, 1, 0);
  cugeo_proj_execution* execution = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace, &io,
                        reinterpret_cast<uintptr_t>(stream), &execution, error),
        *error, "enqueue zero rows");
  check(cugeo_proj_execution_wait(execution, error), *error,
        "wait zero rows");
  cugeo_proj_execution_release(execution);
  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
}


void run_lifecycle(const Profile& profile, cugeo_proj_plan* plan,
                   const Rows& rows, const Result& expected, CUcontext context,
                   cugeo_proj_error* error) {
  constexpr size_t count = 2;
  const size_t bytes = count * sizeof(double);
  double *dx = nullptr, *dy = nullptr, *ox1 = nullptr, *oy1 = nullptr,
         *ox2 = nullptr, *oy2 = nullptr;
  uint8_t *status1 = nullptr, *status2 = nullptr;
  check_cuda(cudaMalloc(&dx, bytes), "cudaMalloc lifecycle x");
  check_cuda(cudaMalloc(&dy, bytes), "cudaMalloc lifecycle y");
  check_cuda(cudaMalloc(&ox1, bytes), "cudaMalloc lifecycle out x1");
  check_cuda(cudaMalloc(&oy1, bytes), "cudaMalloc lifecycle out y1");
  check_cuda(cudaMalloc(&ox2, bytes), "cudaMalloc lifecycle out x2");
  check_cuda(cudaMalloc(&oy2, bytes), "cudaMalloc lifecycle out y2");
  check_cuda(cudaMalloc(&status1, count),
             "cudaMalloc lifecycle status1");
  check_cuda(cudaMalloc(&status2, count),
             "cudaMalloc lifecycle status2");
  cudaStream_t stream1 = nullptr, stream2 = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking),
             "create lifecycle stream1");
  check_cuda(cudaStreamCreateWithFlags(&stream2, cudaStreamNonBlocking),
             "create lifecycle stream2");
  check_cuda(cudaMemcpyAsync(dx, rows.x.data(), bytes, cudaMemcpyHostToDevice,
                             stream1),
             "copy lifecycle x");
  check_cuda(cudaMemcpyAsync(dy, rows.y.data(), bytes, cudaMemcpyHostToDevice,
                             stream1),
             "copy lifecycle y");
  check_cuda(cudaStreamSynchronize(stream1),
             "synchronize lifecycle input");

  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace *workspace1 = nullptr, *workspace2 = nullptr;
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,
                            &prepared, error),
        *error, "prepare lifecycle plan");
  check(cugeo_proj_workspace_create_for_count(prepared, count, 0, 0, nullptr,  &workspace1, error),
        *error, "create lifecycle workspace1");
  check(cugeo_proj_workspace_create_for_count(prepared, count, 0, 0, nullptr,  &workspace2, error),
        *error, "create lifecycle workspace2");
  auto make_io = [&](double* ox, double* oy, uint8_t* status) {
    cugeo_proj_transform_io io{};
    io.abi_size = sizeof(io);
    io.x = contiguous(dx, count);
    io.y = contiguous(dy, count);
    io.out_x = contiguous(ox, count);
    io.out_y = contiguous(oy, count);
    io.status = contiguous_status(status, count);
    return io;
  };
  cugeo_proj_transform_io io1 = make_io(ox1, oy1, status1);
  cugeo_proj_transform_io io2 = make_io(ox2, oy2, status2);

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  check_cuda(cudaStreamBeginCapture(stream1, cudaStreamCaptureModeThreadLocal),
             "begin graph capture");
  cugeo_proj_execution* captured = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace1, &io1,
                        reinterpret_cast<uintptr_t>(stream1), &captured, error),
        *error, "capture enqueue");
  check_cuda(cudaStreamEndCapture(stream1, &graph),
             "end graph capture");
  check_cuda(cudaGraphInstantiate(&graph_exec, graph, 0),
             "instantiate graph");
  for (int replay = 0; replay < 2; ++replay) {
    check_cuda(cudaGraphLaunch(graph_exec, stream1), "launch graph");
    check(cugeo_proj_execution_wait(captured, error), *error,
          "wait graph replay");
  }
  check_cuda(cudaGraphExecDestroy(graph_exec), "destroy graph exec");
  check_cuda(cudaGraphDestroy(graph), "destroy graph");
  cugeo_proj_execution_release(captured);

  cugeo_proj_execution *execution1 = nullptr, *execution2 = nullptr;
  check(cugeo_proj_enqueue(prepared, workspace1, &io1,
                        reinterpret_cast<uintptr_t>(stream1), &execution1,
                        error),
        *error, "enqueue concurrent workspace1");
  check(cugeo_proj_enqueue(prepared, workspace2, &io2,
                        reinterpret_cast<uintptr_t>(stream2), &execution2,
                        error),
        *error, "enqueue concurrent workspace2");
  check(cugeo_proj_execution_wait(execution1, error), *error,
        "wait concurrent workspace1");
  check(cugeo_proj_execution_wait(execution2, error), *error,
        "wait concurrent workspace2");
  cugeo_proj_execution_release(execution1);
  cugeo_proj_execution_release(execution2);

  std::array<double, count> got_x{}, got_y{};
  std::array<uint8_t, count> got_status{};
  check_cuda(cudaMemcpy(got_x.data(), ox2, bytes, cudaMemcpyDeviceToHost),
             "read lifecycle x");
  check_cuda(cudaMemcpy(got_y.data(), oy2, bytes, cudaMemcpyDeviceToHost),
             "read lifecycle y");
  check_cuda(cudaMemcpy(got_status.data(), status2, count,
                        cudaMemcpyDeviceToHost),
             "read lifecycle status");
  for (size_t row = 0; row < count; ++row) {
    if (got_status[row] != CUGEO_PROJ_ROW_OK ||
        error_metres(got_x[row], got_y[row], expected.x[row], expected.y[row],
                     false) > kToleranceMetres)
      fail("concurrent workspaces", "result differs from PROJ oracle");
  }

  cugeo_proj_workspace_release(workspace1);
  cugeo_proj_workspace_release(workspace2);
  cugeo_proj_prepared_release(prepared);
  check_cuda(cudaStreamDestroy(stream1), "destroy lifecycle stream1");
  check_cuda(cudaStreamDestroy(stream2), "destroy lifecycle stream2");
  check_cuda(cudaFree(dx), "cudaFree lifecycle x");
  check_cuda(cudaFree(dy), "cudaFree lifecycle y");
  check_cuda(cudaFree(ox1), "cudaFree lifecycle out x1");
  check_cuda(cudaFree(oy1), "cudaFree lifecycle out y1");
  check_cuda(cudaFree(ox2), "cudaFree lifecycle out x2");
  check_cuda(cudaFree(oy2), "cudaFree lifecycle out y2");
  check_cuda(cudaFree(status1), "cudaFree lifecycle status1");
  check_cuda(cudaFree(status2), "cudaFree lifecycle status2");
}

void run_profile(const Profile& profile, CUcontext context,
                 cudaStream_t stream) {
  if (!runtime_supports(profile, context)) return;
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  Rows geographic = forward_rows(profile);
  cugeo_proj_plan* forward = make_plan(profile, false, &error);
  Result projected = host_oracle(profile, forward, geographic, &error);
  const Result descriptor_projected =
      run_strided(profile, forward, geographic, projected, false, false,
                  context, stream, &error);
  if (has_explicit_profile_variant(profile)) {
    const Result contiguous_projected = run_contiguous_without_validity(
        profile, forward, geographic, context, stream, &error);
    require_layout_equivalence(profile, contiguous_projected,
                               descriptor_projected, geographic, false);
  }
  run_strided(profile, forward, geographic, projected, false, true, context,
              stream, &error);
  if (profile.lifecycle) {
    run_zero(profile, forward, context, stream, &error);
    run_lifecycle(profile, forward, geographic, projected, context, &error);
  }

  Rows projected_rows = inverse_rows(projected);
  cugeo_proj_plan* inverse = make_plan(profile, true, &error);
  Result recovered = host_oracle(profile, inverse, projected_rows, &error);
  // PROJ's curved-world inverse iterations may return their own forward
  // inputs with more than one micrometre of angular drift. For that artifact,
  // use the original literal anchors, matching the independent forward-
  // residual qualification metric. Other wrappers compare directly with the
  // independent PROJ inverse.
  if (std::strcmp(profile.artifact, "world") == 0) {
    for (size_t row = 0; row < kRows; ++row) {
      if (recovered.status[row] == CUGEO_PROJ_ROW_OK) {
        recovered.x[row] = geographic.x[row];
        recovered.y[row] = geographic.y[row];
      }
    }
  }
  const Result descriptor_recovered =
      run_strided(profile, inverse, projected_rows, recovered, true, false,
                  context, stream, &error);
  if (has_explicit_profile_variant(profile)) {
    const Result contiguous_recovered = run_contiguous_without_validity(
        profile, inverse, projected_rows, context, stream, &error);
    require_layout_equivalence(profile, contiguous_recovered,
                               descriptor_recovered, projected_rows, true);
  }
  run_strided(profile, inverse, projected_rows, recovered, true, true, context,
              stream, &error);
  if (profile.lifecycle) run_zero(profile, inverse, context, stream, &error);

  cugeo_proj_plan_release(inverse);
  cugeo_proj_plan_release(forward);
}

}  // namespace

int main() {
  CUdevice device;
  CUcontext context;
  if (!open_primary_context(&device, &context)) return 77;
  const FailureScope harness_scope("projection-surface");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create non-default stream");
  for (const Profile& profile : kProfiles) {
    const FailureScope scope(profile_label(profile));
    run_profile(profile, context, stream);
  }
  check_cuda(cudaStreamDestroy(stream), "destroy non-default stream");
  cuDevicePrimaryCtxRelease(device);
  constexpr size_t kProfileCount = sizeof(kProfiles) / sizeof(kProfiles[0]);
  std::printf(
      "PASS: %zu grouped projection profiles, all executable wrapper modes, "
      "both directions, strided AoS, nullable status/NaN, exact in-place, "
      "zero rows, non-default streams, graph replay, and concurrent "
      "workspaces\n",
      kProfileCount - untested_profile_count());
  report_untested_profiles();
  return 0;
}
