// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/proj/geocentric.h"
#include "support/cuda_harness.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <proj.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using cugeo_proj_test::check;
using cugeo_proj_test::check_cuda;
using cugeo_proj_test::contiguous;
using cugeo_proj_test::contiguous_status;
using cugeo_proj_test::expect;

[[noreturn]] void fail(const char *message) {
  std::fprintf(stderr, "Geocentric runtime failure: %s\n", message);
  std::exit(1);
}

cugeo_proj_buffer unused_buffer() {
  return {sizeof(cugeo_proj_buffer), 0, nullptr, 0, 0, 0, 0};
}

struct DeviceBatch {
  double *x = nullptr;
  double *y = nullptr;
  double *z = nullptr;
  double *out_x = nullptr;
  double *out_y = nullptr;
  double *out_z = nullptr;
  uint8_t *validity = nullptr;
  uint8_t *output_validity = nullptr;
  uint8_t *status = nullptr;

  DeviceBatch() = default;
  DeviceBatch(const DeviceBatch &) = delete;
  DeviceBatch &operator=(const DeviceBatch &) = delete;
  DeviceBatch(DeviceBatch &&other) noexcept
      : x(std::exchange(other.x, nullptr)),
        y(std::exchange(other.y, nullptr)),
        z(std::exchange(other.z, nullptr)),
        out_x(std::exchange(other.out_x, nullptr)),
        out_y(std::exchange(other.out_y, nullptr)),
        out_z(std::exchange(other.out_z, nullptr)),
        validity(std::exchange(other.validity, nullptr)),
        output_validity(std::exchange(other.output_validity, nullptr)),
        status(std::exchange(other.status, nullptr)) {}

  ~DeviceBatch() {
    cudaFree(status);
    cudaFree(output_validity);
    cudaFree(validity);
    cudaFree(out_z);
    cudaFree(out_y);
    cudaFree(out_x);
    cudaFree(z);
    cudaFree(y);
    cudaFree(x);
  }
};

size_t padded_bitmap_bytes(size_t count) { return ((count + 7) / 8 + 3) / 4 * 4; }

DeviceBatch allocate(size_t count) {
  DeviceBatch batch;
  check_cuda(cudaMalloc(&batch.x, count * sizeof(double)), "malloc x");
  check_cuda(cudaMalloc(&batch.y, count * sizeof(double)), "malloc y");
  check_cuda(cudaMalloc(&batch.z, count * sizeof(double)), "malloc z");
  check_cuda(cudaMalloc(&batch.out_x, count * sizeof(double)), "malloc out x");
  check_cuda(cudaMalloc(&batch.out_y, count * sizeof(double)), "malloc out y");
  check_cuda(cudaMalloc(&batch.out_z, count * sizeof(double)), "malloc out z");
  check_cuda(cudaMalloc(&batch.validity, (count + 7) / 8), "malloc validity");
  check_cuda(cudaMalloc(&batch.output_validity, padded_bitmap_bytes(count)),
             "malloc output validity");
  check_cuda(cudaMemset(batch.output_validity, 0, padded_bitmap_bytes(count)),
             "clear output validity words");
  check_cuda(cudaDeviceSynchronize(), "wait for output validity clear");
  check_cuda(cudaMalloc(&batch.status, count), "malloc status");
  return batch;
}

cugeo_proj_geocentric_execution_v1 *enqueue_with_ephemeral_descriptors(
    const cugeo_proj_geocentric_prepared_v1 *prepared,
    cugeo_proj_geocentric_workspace_v1 *workspace, const DeviceBatch &device,
    size_t count, cudaStream_t stream, cugeo_proj_error *error) {
  cugeo_proj_bitmap input{sizeof(cugeo_proj_bitmap), 0, device.validity, 1, 0,
                       count};
  cugeo_proj_bitmap output{sizeof(cugeo_proj_bitmap), 0, device.output_validity, 1,
                        0, count};
  cugeo_proj_geocentric_io_v1 io{
      sizeof(io),
      0,
      contiguous(device.x, count),
      contiguous(device.y, count),
      contiguous(device.z, count),
      contiguous(device.out_x, count),
      contiguous(device.out_y, count),
      contiguous(device.out_z, count),
      &input,
      &output,
      contiguous_status(device.status, count),
  };
  cugeo_proj_geocentric_execution_v1 *execution = nullptr;
  if (cugeo_proj_geocentric_enqueue_v1(prepared, workspace, &io,
                                    reinterpret_cast<uintptr_t>(stream),
                                    &execution, error) != CUGEO_PROJ_BUFFER_ERROR ||
      execution != nullptr)
    fail("a partial output validity byte without its aligned word was accepted");
  output.extent_bytes = padded_bitmap_bytes(count);
  check(cugeo_proj_geocentric_enqueue_v1(
            prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream),
            &execution, error),
        *error, "enqueue with ephemeral bitmap descriptors");
  return execution;
}

cugeo_proj_geocentric_plan_v1 make_plan(uint32_t direction) {
  cugeo_proj_geocentric_plan_options_v1 options{
      sizeof(options), CUGEO_PROJ_GEOCENTRIC_WGS84_EPSG_9602_V1, direction,
      3, 1, 0, 0, 0};
  cugeo_proj_geocentric_plan_v1 plan{};
  cugeo_proj_error error{sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_plan_create_v1(&options, &plan, &error), error,
        "create plan");
  return plan;
}

cugeo_proj_geocentric_plan_v1 make_height_zero_plan(uint32_t profile) {
  cugeo_proj_geocentric_plan_options_v1 options{
      sizeof(options),
      profile,
      CUGEO_PROJ_GEOCENTRIC_FORWARD_V1,
      2,
      1,
      0,
      0,
      0};
  cugeo_proj_geocentric_plan_v1 plan{};
  cugeo_proj_error error{sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_plan_create_v1(&options, &plan, &error), error,
        "create height-zero plan");
  return plan;
}

std::vector<uint8_t> run_direction(uint32_t direction, CUcontext context,
                                   cudaStream_t stream, std::vector<double> x,
                                   std::vector<double> y, std::vector<double> z,
                                   uint8_t validity_bits) {
  const size_t count = x.size();
  if (y.size() != count || z.size() != count || count > 7) {
    fail("invalid test fixture");
  }
  cugeo_proj_geocentric_plan_v1 plan = make_plan(direction);
  std::vector<double> expected_x(count);
  std::vector<double> expected_y(count);
  std::vector<double> expected_z(count);
  std::vector<uint8_t> expected_status(count);
  uint8_t expected_validity = 0xa0;
  cugeo_proj_bitmap host_input_validity{
      sizeof(cugeo_proj_bitmap), 0, &validity_bits, 1, 0, count};
  cugeo_proj_bitmap host_output_validity{
      sizeof(cugeo_proj_bitmap), 0, &expected_validity, 1, 0, count};
  cugeo_proj_geocentric_io_v1 host_io{
      sizeof(host_io),
      0,
      contiguous(x.data(), count),
      contiguous(y.data(), count),
      contiguous(z.data(), count),
      contiguous(expected_x.data(), count),
      contiguous(expected_y.data(), count),
      contiguous(expected_z.data(), count),
      &host_input_validity,
      &host_output_validity,
      contiguous_status(expected_status.data(), count),
  };
  cugeo_proj_error error{sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &host_io, &error), error,
        "host oracle");

  DeviceBatch device = allocate(count);
  check_cuda(cudaMemcpyAsync(device.x, x.data(), count * sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "copy x");
  check_cuda(cudaMemcpyAsync(device.y, y.data(), count * sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "copy y");
  check_cuda(cudaMemcpyAsync(device.z, z.data(), count * sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "copy z");
  check_cuda(cudaMemcpyAsync(device.validity, &validity_bits, 1,
                             cudaMemcpyHostToDevice, stream),
             "copy validity");
  uint8_t output_seed = 0xa0;
  check_cuda(cudaMemcpyAsync(device.output_validity, &output_seed, 1,
                             cudaMemcpyHostToDevice, stream),
             "seed output validity");
  cugeo_proj_geocentric_prepared_v1 *prepared = nullptr;
  cugeo_proj_geocentric_workspace_v1 *workspace = nullptr;
  cugeo_proj_geocentric_execution_v1 *execution = nullptr;
  check(cugeo_proj_geocentric_prepare_cuda(
            &plan, reinterpret_cast<uintptr_t>(context), nullptr, &prepared, &error),
        error, "prepare");
  size_t prepared_explain_size = 0;
  check(cugeo_proj_geocentric_prepared_explain_v1(
            prepared, nullptr, 0, &prepared_explain_size, &error),
        error, "prepared explain size");
  std::vector<char> prepared_explain(prepared_explain_size);
  check(cugeo_proj_geocentric_prepared_explain_v1(
            prepared, prepared_explain.data(), prepared_explain.size(),
            &prepared_explain_size, &error),
        error, "prepared explain");
  const std::string prepared_record(prepared_explain.data());
  if (prepared_record.find("cugeo.proj.prepared-explain.v1") ==
          std::string::npos ||
      prepared_record.find("cuda-c-geocentric-fp64-v1") ==
          std::string::npos ||
      prepared_record.find("semantic_fingerprint") == std::string::npos ||
      prepared_record.find("kernel_preload") == std::string::npos) {
    fail("prepared explain does not preserve exact artifact identity");
  }
  check(cugeo_proj_geocentric_workspace_create_for_count_v1(
            prepared, count, &workspace, &error),
        error, "create workspace");
  execution = enqueue_with_ephemeral_descriptors(
      prepared, workspace, device, count, stream, &error);
  volatile uint64_t descriptor_stack_clobber[256]{};
  descriptor_stack_clobber[0] = 1;
  if (execution != workspace) fail("execution does not alias workspace");
  check(cugeo_proj_geocentric_execution_wait_v1(execution, &error), error,
        "wait");

  std::vector<double> actual_x(count);
  std::vector<double> actual_y(count);
  std::vector<double> actual_z(count);
  std::vector<uint8_t> actual_status(count);
  uint8_t actual_validity = 0;
  check_cuda(cudaMemcpyAsync(actual_x.data(), device.out_x,
                             count * sizeof(double), cudaMemcpyDeviceToHost,
                             stream),
             "read x");
  check_cuda(cudaMemcpyAsync(actual_y.data(), device.out_y,
                             count * sizeof(double), cudaMemcpyDeviceToHost,
                             stream),
             "read y");
  check_cuda(cudaMemcpyAsync(actual_z.data(), device.out_z,
                             count * sizeof(double), cudaMemcpyDeviceToHost,
                             stream),
             "read z");
  check_cuda(cudaMemcpyAsync(actual_status.data(), device.status, count,
                             cudaMemcpyDeviceToHost, stream),
             "read status");
  check_cuda(cudaMemcpyAsync(&actual_validity, device.output_validity, 1,
                             cudaMemcpyDeviceToHost, stream),
             "read validity");
  check_cuda(cudaStreamSynchronize(stream), "synchronize reads");
  if (actual_status != expected_status || actual_validity != expected_validity) {
    fail("CUDA status or validity differs from the host oracle");
  }
  PJ_CONTEXT *oracle_context = proj_context_create();
  if (!oracle_context) fail("PROJ comparison context creation failed");
  PJ *raw_forward = proj_create_crs_to_crs(
      oracle_context, "EPSG:4979", "EPSG:4978", nullptr);
  PJ *forward_oracle = raw_forward
      ? proj_normalize_for_visualization(oracle_context, raw_forward) : nullptr;
  proj_destroy(raw_forward);
  if (!forward_oracle) fail("PROJ ECEF comparison operation creation failed");
  size_t compared = 0;
  double maximum_error_metres = 0.0;
  for (size_t row = 0; row < count; ++row) {
    if (expected_status[row] == CUGEO_PROJ_ROW_OK) {
      double error_metres;
      if (direction == CUGEO_PROJ_GEOCENTRIC_FORWARD_V1) {
        error_metres = std::hypot(
            std::hypot(actual_x[row] - expected_x[row],
                       actual_y[row] - expected_y[row]),
            actual_z[row] - expected_z[row]);
      } else {
        proj_errno_reset(forward_oracle);
        const PJ_COORD reference_ecef = proj_trans(
            forward_oracle, PJ_FWD,
            proj_coord(expected_x[row], expected_y[row], expected_z[row], 0.0));
        if (proj_errno(forward_oracle)) fail("PROJ reference forward failed");
        proj_errno_reset(forward_oracle);
        const PJ_COORD actual_ecef = proj_trans(
            forward_oracle, PJ_FWD,
            proj_coord(actual_x[row], actual_y[row], actual_z[row], 0.0));
        if (proj_errno(forward_oracle)) fail("PROJ actual forward failed");
        error_metres = std::hypot(
            std::hypot(actual_ecef.xyz.x - reference_ecef.xyz.x,
                       actual_ecef.xyz.y - reference_ecef.xyz.y),
            actual_ecef.xyz.z - reference_ecef.xyz.z);
      }
      if (!(error_metres <= 1.0e-6)) {
        fail("CUDA coordinate exceeds the one-micrometre physical-error budget");
      }
      ++compared;
      if (error_metres > maximum_error_metres) maximum_error_metres = error_metres;
    } else if (!std::isnan(actual_x[row]) || !std::isnan(actual_y[row]) ||
               !std::isnan(actual_z[row])) {
      fail("rejected CUDA row is not all NaN");
    }
  }
  if (compared == 0) fail("no admitted coordinate comparisons");
  std::printf("geocentric direction=%u compared=%zu maximum_ECEF_metres=%.17g\n",
              direction, compared, maximum_error_metres);
  proj_destroy(forward_oracle);
  proj_context_destroy(oracle_context);
  cugeo_proj_geocentric_execution_release_v1(execution);
  cugeo_proj_geocentric_workspace_release_v1(workspace);
  cugeo_proj_geocentric_prepared_release_v1(prepared);
  return actual_status;
}

void run_height_zero_promotion(CUcontext context, cudaStream_t stream,
                               uint32_t profile, std::vector<double> input_x,
                               std::vector<double> input_y,
                               uint8_t validity_bits) {
  const size_t count = input_x.size();
  if (input_y.size() != count || count > 8) {
    fail("invalid height-zero test fixture");
  }
  cugeo_proj_geocentric_plan_v1 plan = make_height_zero_plan(profile);

  std::vector<double> expected_x(count);
  std::vector<double> expected_y(count);
  std::vector<double> expected_z(count);
  std::vector<uint8_t> expected_status(count);
  uint8_t expected_validity = 0xa0;
  uint8_t host_validity = validity_bits;
  cugeo_proj_bitmap host_input_validity{
      sizeof(cugeo_proj_bitmap), 0, &host_validity, 1, 0, count};
  cugeo_proj_bitmap host_output_validity{
      sizeof(cugeo_proj_bitmap), 0, &expected_validity, 1, 0, count};
  cugeo_proj_geocentric_io_v1 host_io{
      sizeof(host_io),
      0,
      contiguous(input_x.data(), count),
      contiguous(input_y.data(), count),
      unused_buffer(),
      contiguous(expected_x.data(), count),
      contiguous(expected_y.data(), count),
      contiguous(expected_z.data(), count),
      &host_input_validity,
      &host_output_validity,
      contiguous_status(expected_status.data(), count),
  };
  cugeo_proj_error error{sizeof(error), 0, {0}};
  check(cugeo_proj_geocentric_transform_host_v1(&plan, &host_io, &error), error,
        "height-zero host oracle");

  DeviceBatch device = allocate(count);
  check_cuda(cudaMemcpyAsync(device.x, input_x.data(), count * sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "copy height-zero x");
  check_cuda(cudaMemcpyAsync(device.y, input_y.data(), count * sizeof(double),
                             cudaMemcpyHostToDevice, stream),
             "copy height-zero y");
  check_cuda(cudaMemcpyAsync(device.validity, &host_validity, 1,
                             cudaMemcpyHostToDevice, stream),
             "copy height-zero validity");
  uint8_t output_seed = 0xa0;
  check_cuda(cudaMemcpyAsync(device.output_validity, &output_seed, 1,
                             cudaMemcpyHostToDevice, stream),
             "seed height-zero output validity");
  cugeo_proj_bitmap device_input_validity{
      sizeof(cugeo_proj_bitmap), 0, device.validity, 1, 0, count};
  cugeo_proj_bitmap device_output_validity{
      sizeof(cugeo_proj_bitmap), 0, device.output_validity, 1, 0, count};
  cugeo_proj_geocentric_io_v1 device_io{
      sizeof(device_io),
      0,
      contiguous(device.x, count),
      contiguous(device.y, count),
      unused_buffer(),
      contiguous(device.out_x, count),
      contiguous(device.out_y, count),
      contiguous(device.out_z, count),
      &device_input_validity,
      &device_output_validity,
      contiguous_status(device.status, count),
  };

  cugeo_proj_geocentric_prepared_v1 *prepared = nullptr;
  cugeo_proj_geocentric_workspace_v1 *workspace = nullptr;
  check(cugeo_proj_geocentric_prepare_cuda(
            &plan, reinterpret_cast<uintptr_t>(context), nullptr, &prepared, &error),
        error, "prepare height-zero profile");
  size_t prepared_explain_size = 0;
  check(cugeo_proj_geocentric_prepared_explain_v1(
            prepared, nullptr, 0, &prepared_explain_size, &error),
        error, "height-zero prepared explain size");
  std::vector<char> prepared_explain(prepared_explain_size);
  check(cugeo_proj_geocentric_prepared_explain_v1(
            prepared, prepared_explain.data(), prepared_explain.size(),
            &prepared_explain_size, &error),
        error, "height-zero prepared explain");
  const std::string prepared_record(prepared_explain.data());
  if (prepared_record.find("cuda-c-geocentric-fp64-v1") ==
          std::string::npos ||
      (profile ==
           CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1 &&
       (prepared_record.find("cuda-c-cylindrical-fp64-v1") ==
            std::string::npos ||
        prepared_record.find("two-fp64-ordinates-plus-status") ==
            std::string::npos ||
        prepared_record.find("\"bytes_per_row\": 17") ==
            std::string::npos)) ||
      (profile ==
           CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1 &&
       (prepared_record.find("cuda-c-poder-engsager6-v2") ==
            std::string::npos ||
        prepared_record.find("two-fp64-ordinates-plus-status") ==
            std::string::npos ||
        prepared_record.find("\"bytes_per_row\": 17") ==
            std::string::npos))) {
    fail("height-zero prepared explain omits its exact CUDA stages or scratch");
  }
  check(cugeo_proj_geocentric_workspace_create_for_count_v1(
            prepared, count, &workspace, &error),
        error, "create height-zero workspace");

  // The promotion profile has two inputs. A populated z descriptor is not
  // silently ignored, and descriptor rejection happens before any launch.
  cugeo_proj_geocentric_io_v1 invalid_z = device_io;
  invalid_z.z = contiguous(device.z, count);
  cugeo_proj_geocentric_execution_v1 *execution = nullptr;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_geocentric_enqueue_v1(
             prepared, workspace, &invalid_z,
             reinterpret_cast<uintptr_t>(stream), &execution, &error),
         error, "reject noncanonical height-zero z descriptor");
  if (execution != nullptr) {
    fail("rejected height-zero descriptor returned an execution");
  }

  cugeo_proj_geocentric_io_v1 overlapping = device_io;
  overlapping.out_x = overlapping.x;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_geocentric_enqueue_v1(
             prepared, workspace, &overlapping,
             reinterpret_cast<uintptr_t>(stream), &execution, &error),
         error, "reject height-zero input/output overlap");
  if (execution != nullptr) {
    fail("rejected height-zero overlap returned an execution");
  }

  cugeo_proj_geocentric_io_v1 misaligned = device_io;
  misaligned.x.data = static_cast<uint8_t *>(misaligned.x.data) + 1;
  --misaligned.x.extent_bytes;
  expect(CUGEO_PROJ_BUFFER_ERROR,
         cugeo_proj_geocentric_enqueue_v1(
             prepared, workspace, &misaligned,
             reinterpret_cast<uintptr_t>(stream), &execution, &error),
         error, "reject geocentric misaligned effective address");
  if (execution != nullptr) {
    fail("rejected geocentric alignment returned an execution");
  }

  check(cugeo_proj_geocentric_enqueue_v1(
            prepared, workspace, &device_io,
            reinterpret_cast<uintptr_t>(stream), &execution, &error),
        error, "enqueue height-zero profile");
  check(cugeo_proj_geocentric_execution_wait_v1(execution, &error), error,
        "wait height-zero profile");
  cugeo_proj_geocentric_execution_release_v1(execution);

  // Capture keeps the borrowed plan, descriptors, buffers, and workspace live
  // across two replays and releases the workspace only after graph teardown.
  check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
             "begin height-zero graph capture");
  execution = nullptr;
  check(cugeo_proj_geocentric_enqueue_v1(
            prepared, workspace, &device_io,
            reinterpret_cast<uintptr_t>(stream), &execution, &error),
        error, "capture height-zero enqueue");
  cudaGraph_t graph = nullptr;
  check_cuda(cudaStreamEndCapture(stream, &graph),
             "end height-zero graph capture");
  cudaGraphExec_t graph_execution = nullptr;
  check_cuda(cudaGraphInstantiate(&graph_execution, graph, 0),
             "instantiate height-zero graph");
  for (int replay = 0; replay < 2; ++replay) {
    check_cuda(cudaGraphLaunch(graph_execution, stream),
               "launch height-zero graph");
    check(cugeo_proj_geocentric_execution_wait_v1(execution, &error), error,
          "wait height-zero graph replay");
  }

  std::vector<double> actual_x(count);
  std::vector<double> actual_y(count);
  std::vector<double> actual_z(count);
  std::vector<uint8_t> actual_status(count);
  uint8_t actual_validity = 0;
  check_cuda(cudaMemcpyAsync(actual_x.data(), device.out_x,
                             count * sizeof(double), cudaMemcpyDeviceToHost,
                             stream),
             "read height-zero x");
  check_cuda(cudaMemcpyAsync(actual_y.data(), device.out_y,
                             count * sizeof(double), cudaMemcpyDeviceToHost,
                             stream),
             "read height-zero y");
  check_cuda(cudaMemcpyAsync(actual_z.data(), device.out_z,
                             count * sizeof(double), cudaMemcpyDeviceToHost,
                             stream),
             "read height-zero z");
  check_cuda(cudaMemcpyAsync(actual_status.data(), device.status, count,
                             cudaMemcpyDeviceToHost, stream),
             "read height-zero status");
  check_cuda(cudaMemcpyAsync(&actual_validity, device.output_validity, 1,
                             cudaMemcpyDeviceToHost, stream),
             "read height-zero validity");
  check_cuda(cudaStreamSynchronize(stream),
             "synchronize height-zero reads");
  if (actual_status != expected_status || actual_validity != expected_validity) {
    fail("height-zero CUDA status or validity differs from the PROJ host oracle");
  }
  for (size_t row = 0; row < count; ++row) {
    if (expected_status[row] == CUGEO_PROJ_ROW_OK) {
      const double error_metres =
          std::hypot(std::hypot(actual_x[row] - expected_x[row],
                                actual_y[row] - expected_y[row]),
                     actual_z[row] - expected_z[row]);
      if (!(error_metres <= 1.0e-6)) {
        fail("height-zero CUDA coordinate exceeds the one-micrometre budget");
      }
    } else if (!std::isnan(actual_x[row]) || !std::isnan(actual_y[row]) ||
               !std::isnan(actual_z[row])) {
      fail("rejected height-zero CUDA row is not all NaN");
    }
  }

  check_cuda(cudaGraphExecDestroy(graph_execution),
             "destroy height-zero graph execution");
  check_cuda(cudaGraphDestroy(graph), "destroy height-zero graph");
  cugeo_proj_geocentric_execution_release_v1(execution);
  cugeo_proj_geocentric_workspace_release_v1(workspace);
  cugeo_proj_geocentric_prepared_release_v1(prepared);
}

}  // namespace

int main() {
  const cugeo_proj_test::FailureScope scope("Geocentric");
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

  run_direction(
      CUGEO_PROJ_GEOCENTRIC_FORWARD_V1, context, stream,
      {0.0, 90.0, 0.0, 180.0, 0.0, std::numeric_limits<double>::quiet_NaN(),
       45.0},
      {0.0, 0.0, 90.0, -90.0, 91.0, 0.0, 45.0},
      {0.0, 0.0, 0.0, 200000.0, 0.0, 0.0, 0.0}, 0b0011'1111);
  run_direction(
      CUGEO_PROJ_GEOCENTRIC_INVERSE_V1, context, stream,
      {6378137.0, 0.0, 0.0, -6378137.0, 0.0, -3875579.4239024767},
      {0.0, 6378137.0, 0.0, 0.0, 0.0, -63993.18165253072},
      {0.0, 0.0, 6356752.314245179, 0.0, 0.0, 4794298.041069829},
      0b0011'1111);
  const std::vector<uint8_t> boundary_status = run_direction(
      CUGEO_PROJ_GEOCENTRIC_INVERSE_V1, context, stream,
      {6578137.0, -6578137.0, 0.0, 0.0,
       std::nextafter(6578137.0, std::numeric_limits<double>::infinity()),
       0.0, 0.0},
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      {0.0, 0.0, 6156752.314245179, -6156752.314245179, 0.0,
       std::nextafter(6156752.314245179, 0.0),
       std::nextafter(-6156752.314245179, 0.0)},
      0b0111'1111);
  const std::vector<uint8_t> expected_boundary_status{
      CUGEO_PROJ_ROW_OK,
      CUGEO_PROJ_ROW_OK,
      CUGEO_PROJ_ROW_OK,
      CUGEO_PROJ_ROW_OK,
      CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
      CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
      CUGEO_PROJ_ROW_OUT_OF_DOMAIN};
  if (boundary_status != expected_boundary_status) {
    fail("inverse boundary rows violate the registered ECEF domain");
  }
  const std::vector<uint8_t> polar_status = run_direction(
      CUGEO_PROJ_GEOCENTRIC_INVERSE_V1, context, stream,
      {0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 6160000.0},
      {0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0},
      {6556752.314245179, -6556752.314245179,
       std::nextafter(6556752.314245179,
                      std::numeric_limits<double>::infinity()),
       std::nextafter(-6556752.314245179,
                      -std::numeric_limits<double>::infinity()),
       -6156752.314245179, 6156752.314245179, 0.0},
      0b0111'1111);
  const std::vector<uint8_t> expected_polar_status{
      CUGEO_PROJ_ROW_OK,
      CUGEO_PROJ_ROW_OK,
      CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
      CUGEO_PROJ_ROW_OUT_OF_DOMAIN,
      CUGEO_PROJ_ROW_OK,
      CUGEO_PROJ_ROW_OK,
      CUGEO_PROJ_ROW_OUT_OF_DOMAIN};
  if (polar_status != expected_polar_status) {
    fail("inverse polar-axis or off-axis rows violate the registered ECEF domain");
  }
  run_height_zero_promotion(
      context, stream, CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1,
      {-180.0,
       std::nextafter(-180.0, -std::numeric_limits<double>::infinity()), -0.0,
       90.0, 180.0,
       std::nextafter(180.0, std::numeric_limits<double>::infinity()),
       std::numeric_limits<double>::quiet_NaN(), 45.0},
      {0.0, 0.0, 90.0, -90.0, 45.0, 0.0, 0.0, 45.0}, 0b0111'1111);
  run_height_zero_promotion(
      context, stream,
      CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1,
      {-20037508.342789244,
       std::nextafter(-20037508.342789244,
                      -std::numeric_limits<double>::infinity()),
       -0.0, 10018754.171394622, 20037508.342789244,
       std::nextafter(20037508.342789244,
                      std::numeric_limits<double>::infinity()),
       std::numeric_limits<double>::quiet_NaN(), 0.0},
      {0.0, 0.0, 0.0, 0.0, 20037508.342789248, 0.0, 0.0, 0.0},
      0b0111'1111);
  run_height_zero_promotion(
      context, stream,
      CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1,
      {166021.44308054057,
       std::nextafter(100000.0, -std::numeric_limits<double>::infinity()),
       500000.000000001, 833978.5569194613, 100000.0, 900000.0,
       std::numeric_limits<double>::quiet_NaN(), 448252.0013753649},
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5411954.909947274},
      0b0111'1111);

  check_cuda(cudaStreamDestroy(stream), "destroy stream");
  cuCtxSetCurrent(nullptr);
  cuDevicePrimaryCtxRelease(device);
  std::puts("PASS geocentric 3D forward/inverse, geographic height-zero, and "
            "projected-surface height-zero contracts");
  return 0;
}
