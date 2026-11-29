// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/frame.h"
#include "cugeo/proj/helmert.h"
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

struct FrameObjects {
  cugeo_proj_frame_plan* plan = nullptr;
  cugeo_proj_frame_prepared* prepared = nullptr;
};

FrameObjects make_frame(uint32_t direction, CUcontext context,
                        cugeo_proj_error* error) {
  cugeo_proj_frame_plan_options options{sizeof(cugeo_proj_frame_plan_options),
                                     CUGEO_PROJ_FRAME_QATAR_GRID_TO_UTM39N,
                                     direction, 3, 1, 0, 0, 0};
  FrameObjects result;
  check(cugeo_proj_frame_plan_create(&options, &result.plan, error), *error,
        "create frame plan");
  check(cugeo_proj_frame_prepare_cuda(result.plan,
                                    reinterpret_cast<uintptr_t>(context), nullptr,
                                    &result.prepared, error),
        *error, "prepare frame plan");
  return result;
}

void release_frame(FrameObjects* objects) {
  cugeo_proj_frame_prepared_release(objects->prepared);
  cugeo_proj_frame_plan_release(objects->plan);
  *objects = {};
}

struct FrameDeviceIo {
  double *x = nullptr, *y = nullptr, *z = nullptr;
  double *out_x = nullptr, *out_y = nullptr, *out_z = nullptr;
  uint8_t* status = nullptr;
  cugeo_proj_transform_io_3d io{};
};

FrameDeviceIo make_frame_io(Geographic3 input, cudaStream_t stream) {
  FrameDeviceIo d;
  check_cuda(cudaMalloc(&d.x, sizeof(double)), "frame malloc x");
  check_cuda(cudaMalloc(&d.y, sizeof(double)), "frame malloc y");
  check_cuda(cudaMalloc(&d.z, sizeof(double)), "frame malloc z");
  check_cuda(cudaMalloc(&d.out_x, sizeof(double)), "frame malloc output x");
  check_cuda(cudaMalloc(&d.out_y, sizeof(double)), "frame malloc output y");
  check_cuda(cudaMalloc(&d.out_z, sizeof(double)), "frame malloc output z");
  check_cuda(cudaMalloc(&d.status, 1), "frame malloc status");
  check_cuda(cudaMemcpyAsync(d.x, &input.lon, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "frame copy x");
  check_cuda(cudaMemcpyAsync(d.y, &input.lat, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "frame copy y");
  check_cuda(cudaMemcpyAsync(d.z, &input.height, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "frame copy z");
  d.io.abi_size = sizeof(d.io);
  d.io.x = contiguous(d.x, 1);
  d.io.y = contiguous(d.y, 1);
  d.io.z = contiguous(d.z, 1);
  d.io.out_x = contiguous(d.out_x, 1);
  d.io.out_y = contiguous(d.out_y, 1);
  d.io.out_z = contiguous(d.out_z, 1);
  d.io.status = contiguous_status(d.status, 1);
  return d;
}

void release_frame_io(FrameDeviceIo* d) {
  cudaFree(d->x);
  cudaFree(d->y);
  cudaFree(d->z);
  cudaFree(d->out_x);
  cudaFree(d->out_y);
  cudaFree(d->out_z);
  cudaFree(d->status);
  *d = {};
}

void check_frame_result(const FrameDeviceIo& d, Geographic3 expected,
                        cudaStream_t stream, const char* operation) {
  check_cuda(cudaStreamSynchronize(stream), operation);
  Geographic3 got{};
  uint8_t status = 255;
  check_cuda(cudaMemcpy(&got.lon, d.out_x, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read frame x");
  check_cuda(cudaMemcpy(&got.lat, d.out_y, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read frame y");
  check_cuda(cudaMemcpy(&got.height, d.out_z, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read frame z");
  check_cuda(cudaMemcpy(&status, d.status, 1, cudaMemcpyDeviceToHost),
             "read frame status");
  if (status != CUGEO_PROJ_ROW_OK || std::abs(got.lon - expected.lon) > 1e-6 ||
      std::abs(got.lat - expected.lat) > 1e-6 ||
      std::abs(got.height - expected.height) > 1e-6) {
    std::fprintf(stderr,
                 "Helmert/frame %s: got %.17g %.17g %.17g status %u; "
                 "expected %.17g %.17g %.17g\n",
                 operation, got.lon, got.lat, got.height,
                 static_cast<unsigned>(status), expected.lon, expected.lat,
                 expected.height);
    std::exit(1);
  }
}

void run_frame_direction(uint32_t direction, Geographic3 input,
                         Geographic3 expected, CUcontext context,
                         cudaStream_t stream) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  FrameObjects objects = make_frame(direction, context, &error);
  cugeo_proj_frame_workspace* workspace = nullptr;
  check(cugeo_proj_frame_workspace_create_for_count(objects.prepared, 1, &workspace,
                                                  &error),
        error, "create frame scalar workspace");
  FrameDeviceIo d = make_frame_io(input, stream);
  cugeo_proj_frame_workspace* execution = nullptr;
  cugeo_proj_transform_io_3d misaligned = d.io;
  misaligned.x.data = static_cast<uint8_t*>(misaligned.x.data) + 1;
  --misaligned.x.extent_bytes;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_frame_enqueue_3d(objects.prepared, workspace, &misaligned,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &execution, &error),
         error, "reject frame misaligned effective address");
  if (execution != nullptr)
    fail("frame alignment validation", "returned an execution");
  cugeo_proj_status_buffer shared_causes = d.io.status;
  cugeo_proj_transform_io_3d causes_on_status = d.io;
  causes_on_status.failure_causes = &shared_causes;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_frame_enqueue_3d(objects.prepared, workspace,
                                  &causes_on_status,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &execution, &error),
         error, "reject frame failure causes that overlap status");
  if (execution != nullptr)
    fail("frame failure cause validation", "returned an execution");
  check(cugeo_proj_frame_enqueue_3d(objects.prepared, workspace, &d.io,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &execution, &error),
        error, "enqueue frame scalar");
  if (execution != workspace)
    fail("frame execution identity", "workspace is not execution handle");
  check(cugeo_proj_frame_execution_wait(execution, &error), error,
        "wait frame scalar");
  check_frame_result(d, expected, stream, "frame scalar numerical result");
  cugeo_proj_frame_execution_release(execution);
  release_frame_io(&d);
  cugeo_proj_frame_workspace_release(workspace);
  release_frame(&objects);
}

void run_frame_status(uint32_t direction, Geographic3 input,
                      uint8_t expected_status, CUcontext context,
                      cudaStream_t stream) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  FrameObjects objects = make_frame(direction, context, &error);
  cugeo_proj_frame_workspace* workspace = nullptr;
  check(cugeo_proj_frame_workspace_create_for_count(objects.prepared, 1, &workspace,
                                                  &error),
        error, "create frame domain workspace");
  FrameDeviceIo d = make_frame_io(input, stream);
  uint8_t* cause_data = nullptr;
  check_cuda(cudaMalloc(&cause_data, 1), "frame malloc cause");
  check_cuda(cudaMemsetAsync(cause_data, 0xff, 1, stream), "frame clear cause");
  cugeo_proj_status_buffer causes = contiguous_status(cause_data, 1);
  d.io.failure_causes = &causes;
  cugeo_proj_frame_workspace* execution = nullptr;
  check(cugeo_proj_frame_enqueue_3d(objects.prepared, workspace, &d.io,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &execution, &error),
        error, "enqueue frame domain row");
  check(cugeo_proj_frame_execution_wait(execution, &error), error,
        "wait frame domain row");
  Geographic3 got{};
  uint8_t status = 255;
  check_cuda(cudaMemcpy(&got.lon, d.out_x, sizeof(double), cudaMemcpyDeviceToHost),
             "read frame domain x");
  check_cuda(cudaMemcpy(&got.lat, d.out_y, sizeof(double), cudaMemcpyDeviceToHost),
             "read frame domain y");
  check_cuda(cudaMemcpy(&got.height, d.out_z, sizeof(double), cudaMemcpyDeviceToHost),
             "read frame domain height");
  check_cuda(cudaMemcpy(&status, d.status, 1, cudaMemcpyDeviceToHost),
             "read frame domain status");
  uint8_t cause = 255;
  check_cuda(cudaMemcpy(&cause, cause_data, 1, cudaMemcpyDeviceToHost),
             "read frame domain cause");
  cudaFree(cause_data);
  const uint8_t expected_cause =
      expected_status == CUGEO_PROJ_ROW_INVALID_INPUT
          ? CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT
      : expected_status == CUGEO_PROJ_ROW_OUT_OF_DOMAIN
          ? CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN
          : CUGEO_PROJ_ROW_FAILURE_NONE;
  if (cause != expected_cause) {
    std::fprintf(stderr,
                 "Helmert/frame failure cause: status %u, cause %u, "
                 "expected %u\n",
                 static_cast<unsigned>(status), static_cast<unsigned>(cause),
                 static_cast<unsigned>(expected_cause));
    std::exit(1);
  }
  if (status != expected_status) {
    std::fprintf(stderr,
                 "Helmert/frame public domain status: input %.17g %.17g %.17g; "
                 "got %u, expected %u\n",
                 input.lon, input.lat, input.height,
                 static_cast<unsigned>(status),
                 static_cast<unsigned>(expected_status));
    std::exit(1);
  }
  if (expected_status == CUGEO_PROJ_ROW_OK) {
    if (!std::isfinite(got.lon) || !std::isfinite(got.lat) ||
        !std::isfinite(got.height))
      fail("frame public domain output", "accepted row is not finite");
  } else if (!std::isnan(got.lon) || !std::isnan(got.lat) ||
             !std::isnan(got.height)) {
    fail("frame public domain output", "rejected row is not all NaN");
  }
  cugeo_proj_frame_execution_release(execution);
  release_frame_io(&d);
  cugeo_proj_frame_workspace_release(workspace);
  release_frame(&objects);
}

void run_frame_inverse_public_domain(CUcontext context, cudaStream_t stream) {
  constexpr double x_min = 468521.62963301654;
  constexpr double x_max = 568795.3077858874;
  constexpr double y_min = 2715194.691324701;
  constexpr double y_max = 2898092.8430499462;
  constexpr double h_min = -200030.71127295776;
  constexpr double h_max = 199973.794545956;
  // The forward image is curved, so component-wise extrema must retain their
  // correlated ordinates.  Combining an x extremum with an arbitrary midpoint
  // can be inside the bounding envelope while outside the actual operation.
  const Geographic3 anchors[] = {
      {x_min, 2715232.97194598, -200029.18344010133},
      {x_max, 2715364.919952748, 199970.7514923839},
      {499840.1978094272, y_min, 199971.7931160992},
      {567858.8805805373, y_max, -200029.17524174694},
      {568789.364248497, 2715368.100148818, h_min},
      {468950.4284547317, 2897947.732699503, h_max},
  };
  for (const Geographic3 input : anchors)
    run_frame_status(CUGEO_PROJ_HELMERT_INVERSE_V1, input, CUGEO_PROJ_ROW_OK,
                     context, stream);

  Geographic3 outside[6];
  std::copy(std::begin(anchors), std::end(anchors), std::begin(outside));
  outside[0].lon = std::nextafter(x_min, -INFINITY);
  outside[1].lon = std::nextafter(x_max, INFINITY);
  outside[2].lat = std::nextafter(y_min, -INFINITY);
  outside[3].lat = std::nextafter(y_max, INFINITY);
  outside[4].height = std::nextafter(h_min, -INFINITY);
  outside[5].height = std::nextafter(h_max, INFINITY);
  for (const Geographic3 input : outside)
    run_frame_status(CUGEO_PROJ_HELMERT_INVERSE_V1, input,
                     CUGEO_PROJ_ROW_OUT_OF_DOMAIN, context, stream);

  Geographic3 invalid = anchors[0];
  invalid.lon = std::numeric_limits<double>::quiet_NaN();
  run_frame_status(CUGEO_PROJ_HELMERT_INVERSE_V1, invalid,
                   CUGEO_PROJ_ROW_INVALID_INPUT, context, stream);
}

struct FrameRow {
  double x;
  double y;
  double z;
};

void run_frame_rows_and_layouts(CUcontext context, cudaStream_t stream) {
  constexpr size_t n = 5;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  FrameRow input[n] = {{200000.0, 400000.0, 10.0},
                       {nan, 400000.0, 10.0},
                       {200000.0, 400000.0, 10.0},
                       {0.0, 0.0, 10.0},
                       {210000.0, 410000.0, -20.0}};
  FrameRow *device_input = nullptr, *device_output = nullptr;
  StatusSlot* device_status = nullptr;
  uint8_t *device_input_validity = nullptr, *device_output_validity = nullptr;
  check_cuda(cudaMalloc(&device_input, sizeof(input)), "malloc frame AoS input");
  check_cuda(cudaMalloc(&device_output, sizeof(input)), "malloc frame AoS output");
  check_cuda(cudaMalloc(&device_status, n * sizeof(StatusSlot)),
             "malloc frame strided status");
  check_cuda(cudaMalloc(&device_input_validity, 1),
             "malloc frame input validity");
  check_cuda(cudaMalloc(&device_output_validity, 4),
             "malloc frame output validity");
  check_cuda(cudaMemsetAsync(device_output_validity, 0, 4, stream),
             "clear frame output validity words");
  const uint8_t input_validity = 0xd8;  // bit offset 3; row 2 is null.
  const uint8_t output_seed = 0x07;
  check_cuda(cudaMemcpyAsync(device_input, input, sizeof(input),
                             cudaMemcpyHostToDevice, stream),
             "copy frame AoS input");
  check_cuda(cudaMemsetAsync(device_output, 0xa5, sizeof(input), stream),
             "seed frame AoS output");
  check_cuda(cudaMemsetAsync(device_status, 0xa5, n * sizeof(StatusSlot), stream),
             "seed frame strided status");
  check_cuda(cudaMemcpyAsync(device_input_validity, &input_validity, 1,
                             cudaMemcpyHostToDevice, stream),
             "copy frame input validity");
  check_cuda(cudaMemcpyAsync(device_output_validity, &output_seed, 1,
                             cudaMemcpyHostToDevice, stream),
             "seed frame output validity");
  cugeo_proj_bitmap input_bitmap{sizeof(cugeo_proj_bitmap), 0, device_input_validity,
                              1, 3, n};
  cugeo_proj_bitmap output_bitmap{sizeof(cugeo_proj_bitmap), 0,
                               device_output_validity, 4, 3, n};
  cugeo_proj_transform_io_3d io{};
  io.abi_size = sizeof(io);
  io.x = buffer(device_input, sizeof(input), offsetof(FrameRow, x),
                sizeof(FrameRow), n);
  io.y = buffer(device_input, sizeof(input), offsetof(FrameRow, y),
                sizeof(FrameRow), n);
  io.z = buffer(device_input, sizeof(input), offsetof(FrameRow, z),
                sizeof(FrameRow), n);
  io.out_x = buffer(device_output, sizeof(input), offsetof(FrameRow, x),
                    sizeof(FrameRow), n);
  io.out_y = buffer(device_output, sizeof(input), offsetof(FrameRow, y),
                    sizeof(FrameRow), n);
  io.out_z = buffer(device_output, sizeof(input), offsetof(FrameRow, z),
                    sizeof(FrameRow), n);
  io.input_validity = &input_bitmap;
  io.output_validity = &output_bitmap;
  io.status = statuses(reinterpret_cast<uint8_t*>(device_status),
                       n * sizeof(StatusSlot), offsetof(StatusSlot, value),
                       sizeof(StatusSlot), n);
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  FrameObjects objects = make_frame(CUGEO_PROJ_HELMERT_FORWARD_V1, context, &error);
  cugeo_proj_frame_workspace* workspace = nullptr;
  check(cugeo_proj_frame_workspace_create_for_count(objects.prepared, n, &workspace,
                                                  &error),
        error, "create frame AoS workspace");
  cugeo_proj_frame_workspace* execution = nullptr;
  check(cugeo_proj_frame_enqueue_3d(objects.prepared, workspace, &io,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &execution, &error),
        error, "enqueue frame AoS semantics");
  check(cugeo_proj_frame_execution_wait(execution, &error), error,
        "wait frame AoS semantics");
  cugeo_proj_frame_execution_release(execution);
  cugeo_proj_bitmap unpadded_bitmap = output_bitmap;
  unpadded_bitmap.extent_bytes = 1;
  cugeo_proj_transform_io_3d unpadded = io;
  unpadded.output_validity = &unpadded_bitmap;
  execution = nullptr;
  if (cugeo_proj_frame_enqueue_3d(objects.prepared, workspace, &unpadded,
                               reinterpret_cast<uintptr_t>(stream), &execution,
                               &error) != CUGEO_PROJ_BUFFER_ERROR ||
      execution != nullptr ||
      !std::strstr(error.message, "aligned 4-byte word"))
    fail("frame unpadded output validity",
         "a partial byte without its aligned word was accepted");
  FrameRow output[n];
  StatusSlot status[n];
  uint8_t got_validity = 0;
  check_cuda(cudaMemcpy(output, device_output, sizeof(output),
                        cudaMemcpyDeviceToHost),
             "read frame AoS output");
  check_cuda(cudaMemcpy(status, device_status, sizeof(status),
                        cudaMemcpyDeviceToHost),
             "read frame AoS status");
  check_cuda(cudaMemcpy(&got_validity, device_output_validity, 1,
                        cudaMemcpyDeviceToHost),
             "read frame AoS validity");
  const uint8_t expected_status[n] = {
      CUGEO_PROJ_ROW_OK, CUGEO_PROJ_ROW_INVALID_INPUT, CUGEO_PROJ_ROW_NULL_INPUT,
      CUGEO_PROJ_ROW_OUT_OF_DOMAIN, CUGEO_PROJ_ROW_OK};
  for (size_t row = 0; row < n; ++row) {
    if (status[row].value != expected_status[row]) {
      std::fprintf(stderr, "frame row %zu status: expected %u, got %u\n", row,
                   static_cast<unsigned>(expected_status[row]),
                   static_cast<unsigned>(status[row].value));
      std::exit(1);
    }
    for (uint8_t guard : status[row].guard)
      if (guard != 0xa5) fail("frame strided status", "guard was changed");
    if (expected_status[row] != CUGEO_PROJ_ROW_OK &&
        (!std::isnan(output[row].x) || !std::isnan(output[row].y) ||
         !std::isnan(output[row].z)))
      fail("frame failed row", "failed outputs were not all quiet NaNs");
  }
  if (got_validity != 0xdf)
    fail("frame output validity", "bitmap or guard bits differ");
  if (std::abs(output[0].x - 521723.02817329025) > 1e-6 ||
      std::abs(output[0].y - 2804103.4195977417) > 1e-6 ||
      std::abs(output[0].z + 18.55039695650339) > 1e-6)
    fail("frame AoS numerical result", "unexpected valid-row output");

  cugeo_proj_frame_workspace_release(workspace);
  release_frame(&objects);
  cudaFree(device_input);
  cudaFree(device_output);
  cudaFree(device_status);
  cudaFree(device_input_validity);
  cudaFree(device_output_validity);
}

void run_frame_lifecycle(CUdevice device, CUcontext context,
                         cudaStream_t stream) {
  cugeo_proj_error error{sizeof(cugeo_proj_error), 0, {0}};
  FrameObjects objects = make_frame(CUGEO_PROJ_HELMERT_FORWARD_V1, context, &error);
  cugeo_proj_frame_workspace *workspace_a = nullptr, *workspace_b = nullptr;
  check(cugeo_proj_frame_workspace_create_for_count(objects.prepared, 1,
                                                  &workspace_a, &error),
        error, "create frame workspace A");
  check(cugeo_proj_frame_workspace_create_for_count(objects.prepared, 1,
                                                  &workspace_b, &error),
        error, "create frame workspace B");
  FrameDeviceIo a = make_frame_io({200000.0, 400000.0, 10.0}, stream);
  FrameDeviceIo b = make_frame_io({200000.0, 400000.0, 10.0}, stream);
  check_cuda(cudaStreamSynchronize(stream), "stage concurrent frame inputs");
  cudaStream_t stream_b = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking),
             "create concurrent frame stream");
  auto overflow = a.io;
  overflow.x.data = reinterpret_cast<void*>(UINTPTR_MAX - 3);
  overflow.x.extent_bytes = 8;
  cugeo_proj_frame_workspace* rejected = nullptr;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &overflow,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &rejected, &error),
         error, "reject overflowing frame allocation extent");
  cugeo_proj_error invalid_error{0, 73, {0}};
  invalid_error.message[0] = 'y';
  auto* untouched = reinterpret_cast<cugeo_proj_frame_execution*>(uintptr_t{1});
  if (cugeo_proj_frame_enqueue_3d(
          objects.prepared, workspace_a, &a.io,
          reinterpret_cast<uintptr_t>(stream), &untouched, &invalid_error) !=
          CUGEO_PROJ_INVALID_ARGUMENT ||
      untouched != reinterpret_cast<cugeo_proj_frame_execution*>(uintptr_t{1}) ||
      invalid_error.code != 73 || invalid_error.message[0] != 'y')
    fail("frame error ABI", "output or invalid error storage was modified");
  cugeo_proj_frame_workspace *execution_a = nullptr, *execution_b = nullptr;
  check(cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &a.io,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &execution_a, &error),
        error, "enqueue concurrent frame A");
  expect(CUGEO_PROJ_WORKSPACE_BUSY,
         cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &a.io,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &rejected, &error),
         error, "reject busy frame workspace");
  if (rejected != nullptr)
    fail("busy frame workspace", "returned a rejected execution");
  check(cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_b, &b.io,
                                  reinterpret_cast<uintptr_t>(stream_b),
                                  &execution_b, &error),
        error, "enqueue concurrent frame B");
  check(cugeo_proj_frame_execution_wait(execution_a, &error), error,
        "wait concurrent frame A");
  check(cugeo_proj_frame_execution_wait(execution_b, &error), error,
        "wait concurrent frame B");
  int complete = 0;
  check(cugeo_proj_frame_execution_query(execution_a, &complete, &error), error,
        "query completed frame execution");
  if (complete != 1)
    fail("frame completion query", "waited execution is not complete");
  expect(CUGEO_PROJ_WORKSPACE_BUSY,
         cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &a.io,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &rejected, &error),
         error, "workspace stays busy until execution release");
  cugeo_proj_frame_execution_release(execution_a);
  cugeo_proj_frame_execution_release(execution_b);
  check_frame_result(a,
                     {521723.02817329025, 2804103.4195977417,
                      -18.55039695650339},
                     stream, "concurrent frame A");
  check_frame_result(b,
                     {521723.02817329025, 2804103.4195977417,
                      -18.55039695650339},
                     stream_b, "concurrent frame B");

  // Exact full in-place is allowed. Partial and cross aliases are rejected.
  const double in_place_x = 200000.0;
  const double in_place_y = 400000.0;
  const double in_place_z = 10.0;
  check_cuda(cudaMemcpyAsync(a.x, &in_place_x, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "seed frame in-place x");
  check_cuda(cudaMemcpyAsync(a.y, &in_place_y, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "seed frame in-place y");
  check_cuda(cudaMemcpyAsync(a.z, &in_place_z, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "seed frame in-place z");
  auto inplace = a.io;
  inplace.out_x = inplace.x;
  inplace.out_y = inplace.y;
  inplace.out_z = inplace.z;
  check(cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &inplace,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &execution_a, &error),
        error, "enqueue frame exact in-place");
  check(cugeo_proj_frame_execution_wait(execution_a, &error), error,
        "wait frame exact in-place");
  cugeo_proj_frame_execution_release(execution_a);
  double in_place_values[3]{};
  check_cuda(cudaMemcpy(&in_place_values[0], a.x, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read frame in-place x");
  check_cuda(cudaMemcpy(&in_place_values[1], a.y, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read frame in-place y");
  check_cuda(cudaMemcpy(&in_place_values[2], a.z, sizeof(double),
                        cudaMemcpyDeviceToHost),
             "read frame in-place z");
  if (std::abs(in_place_values[0] - 521723.02817329025) > 1e-6 ||
      std::abs(in_place_values[1] - 2804103.4195977417) > 1e-6 ||
      std::abs(in_place_values[2] + 18.55039695650339) > 1e-6)
    fail("frame exact in-place", "unexpected result");
  auto partial = a.io;
  partial.out_x = partial.x;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &partial,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &rejected, &error),
         error, "reject frame partial in-place");
  auto cross = a.io;
  cross.out_x = cross.y;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &cross,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &rejected, &error),
         error, "reject frame cross-field overlap");

  // Zero rows need no workspace capacity or device storage.
  cugeo_proj_frame_workspace* empty_workspace = nullptr;
  check(cugeo_proj_frame_workspace_create_for_count(objects.prepared, 0,
                                                  &empty_workspace, &error),
        error, "create zero-row frame workspace");
  cugeo_proj_transform_io_3d empty{};
  empty.abi_size = sizeof(empty);
  empty.x = empty.y = empty.z = empty.out_x = empty.out_y = empty.out_z =
      buffer(nullptr, 0, 0, sizeof(double), 0);
  empty.status = statuses(nullptr, 0, 0, 1, 0);
  cugeo_proj_frame_workspace* empty_execution = nullptr;
  check(cugeo_proj_frame_enqueue_3d(objects.prepared, empty_workspace, &empty,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &empty_execution, &error),
        error, "enqueue zero-row frame");
  check(cugeo_proj_frame_execution_wait(empty_execution, &error), error,
        "wait zero-row frame");
  cugeo_proj_frame_execution_release(empty_execution);
  cugeo_proj_frame_workspace_release(empty_workspace);

  // Capture and replay the allocation-free prepared graph.
  const double capture_x = 200000.0;
  const double capture_y = 400000.0;
  const double capture_z = 10.0;
  check_cuda(cudaMemcpyAsync(a.x, &capture_x, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "seed frame graph x");
  check_cuda(cudaMemcpyAsync(a.y, &capture_y, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "seed frame graph y");
  check_cuda(cudaMemcpyAsync(a.z, &capture_z, sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "seed frame graph z");
  check_cuda(cudaStreamSynchronize(stream), "wait frame graph seeds");
  check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
             "begin frame graph capture");
  cugeo_proj_frame_workspace* captured = nullptr;
  check(cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &a.io,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &captured, &error),
        error, "capture frame enqueue");
  cudaGraph_t graph = nullptr;
  check_cuda(cudaStreamEndCapture(stream, &graph), "end frame graph capture");
  cudaGraphExec_t graph_execution = nullptr;
  check_cuda(cudaGraphInstantiate(&graph_execution, graph, 0),
             "instantiate frame graph");
  check_cuda(cudaGraphLaunch(graph_execution, stream), "launch frame graph 1");
  check(cugeo_proj_frame_execution_wait(captured, &error), error,
        "wait captured frame graph");
  check_cuda(cudaGraphLaunch(graph_execution, stream), "launch frame graph 2");
  check_cuda(cudaStreamSynchronize(stream), "wait frame graph replay");
  cugeo_proj_frame_execution_release(captured);
  check_cuda(cudaGraphExecDestroy(graph_execution),
             "destroy frame graph execution");
  check_cuda(cudaGraphDestroy(graph), "destroy frame graph");

  // Context ownership applies to prepared plans, workspaces, streams, and all
  // public device pointers.
  CUcontext secondary = nullptr;
  check_driver(cuCtxCreate(&secondary, nullptr, CU_CTX_SCHED_AUTO, device),
               "create frame secondary context");
  double* foreign = nullptr;
  cudaStream_t foreign_stream = nullptr;
  check_cuda(cudaMalloc(&foreign, sizeof(double)), "malloc frame foreign pointer");
  check_cuda(cudaStreamCreateWithFlags(&foreign_stream, cudaStreamNonBlocking),
             "create frame foreign stream");
  cugeo_proj_frame_workspace* wrong_workspace = nullptr;
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_frame_workspace_create_for_count(objects.prepared, 1,
                                                   &wrong_workspace, &error),
         error, "reject frame workspace in wrong current context");
  check_driver(cuCtxSetCurrent(context), "restore frame primary context");
  auto wrong_pointer = a.io;
  wrong_pointer.x = contiguous(foreign, 1);
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_frame_enqueue_3d(objects.prepared, workspace_a, &wrong_pointer,
                                  reinterpret_cast<uintptr_t>(stream),
                                  &rejected, &error),
         error, "reject frame foreign pointer");
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_frame_enqueue_3d(
             objects.prepared, workspace_a, &a.io,
             reinterpret_cast<uintptr_t>(foreign_stream), &rejected, &error),
         error, "reject frame foreign stream");
  check_driver(cuCtxSetCurrent(secondary), "select frame secondary context");
  check_cuda(cudaStreamDestroy(foreign_stream), "destroy frame foreign stream");
  check_cuda(cudaFree(foreign), "free frame foreign pointer");
  check_driver(cuCtxDestroy(secondary), "destroy frame secondary context");
  check_driver(cuCtxSetCurrent(context), "restore frame context after destroy");

  // Releasing an active workspace waits for completion before freeing its
  // internal scratch and event.
  cugeo_proj_frame_workspace* lifetime_workspace = nullptr;
  check(cugeo_proj_frame_workspace_create_for_count(objects.prepared, 1,
                                                  &lifetime_workspace, &error),
        error, "create frame lifetime workspace");
  FrameDeviceIo lifetime =
      make_frame_io({200000.0, 400000.0, 10.0}, stream);
  cugeo_proj_frame_workspace* lifetime_execution = nullptr;
  check(cugeo_proj_frame_enqueue_3d(
            objects.prepared, lifetime_workspace, &lifetime.io,
            reinterpret_cast<uintptr_t>(stream), &lifetime_execution, &error),
        error, "enqueue frame before workspace release");
  cugeo_proj_frame_workspace_release(lifetime_workspace);
  check_frame_result(lifetime,
                     {521723.02817329025, 2804103.4195977417,
                      -18.55039695650339},
                     stream, "frame workspace release waits");
  release_frame_io(&lifetime);

  check_cuda(cudaStreamDestroy(stream_b), "destroy concurrent frame stream");
  release_frame_io(&a);
  release_frame_io(&b);
  cugeo_proj_frame_workspace_release(workspace_a);
  cugeo_proj_frame_workspace_release(workspace_b);
  release_frame(&objects);
}

void run_frame_second_context(CUdevice device, CUcontext primary) {
  CUcontext secondary = nullptr;
  check_driver(cuCtxCreate(&secondary, nullptr, CU_CTX_SCHED_AUTO, device),
               "create runnable frame second context");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create runnable frame second-context stream");
  run_frame_direction(CUGEO_PROJ_HELMERT_FORWARD_V1,
                      {200000.0, 400000.0, 10.0},
                      {521723.02817329025, 2804103.4195977417,
                       -18.55039695650339},
                      secondary, stream);
  check_cuda(cudaStreamDestroy(stream),
             "destroy runnable frame second-context stream");
  check_driver(cuCtxDestroy(secondary), "destroy runnable frame second context");
  check_driver(cuCtxSetCurrent(primary), "restore primary after second context");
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

  run_frame_direction(CUGEO_PROJ_HELMERT_FORWARD_V1,
                      {200000.0, 400000.0, 10.0},
                      {521723.02817329025, 2804103.4195977417,
                       -18.55039695650339},
                      context, stream);
  run_frame_direction(CUGEO_PROJ_HELMERT_INVERSE_V1,
                      {521723.02817329025, 2804103.4195977417,
                       -18.55039695650339},
                      {200000.0001494811, 399999.9998828672,
                       10.000153416767716},
                      context, stream);
  run_frame_inverse_public_domain(context, stream);
  run_frame_rows_and_layouts(context, stream);
  run_frame_lifecycle(device, context, stream);
  run_frame_second_context(device, context);

  check_cuda(cudaStreamDestroy(stream),
             "destroy Helmert/frame non-default stream");
  check_driver(cuDevicePrimaryCtxRelease(device), "release primary context");
  std::puts(
      "PASS: native frame directions, public inverse domain, row semantics, "
      "AoS/in-place/overlap, zero rows, streams, contexts, lifecycle, "
      "concurrent workspaces, and graph replay");
  return 0;
}
