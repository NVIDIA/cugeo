// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Optional two-dimensional row causes on CUDA. The host transform, whose rows
// PROJ computes, is the oracle for each row's status and cause.
#include "cugeo/proj/proj.h"
#include "cuda_api_error_probes.h"
#include "support/cuda_harness.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using cugeo_proj_test::check;
using cugeo_proj_test::check_cuda;
using cugeo_proj_test::check_driver;
using cugeo_proj_test::contiguous;
using cugeo_proj_test::fail;
using cugeo_proj_test::statuses;

constexpr size_t kCauseOffset = 1;
constexpr size_t kCauseStride = 3;
constexpr uint8_t kGuard = 0xA5;
constexpr uint8_t kSentinel = 0x5A;

cugeo_proj_error new_error() { return cugeo_proj_error{sizeof(cugeo_proj_error), 0, {0}}; }

size_t bitmap_bytes(size_t count) { return ((count + 7) / 8 + 3) / 4 * 4; }

size_t strided_extent(size_t count) {
  return count == 0 ? kCauseOffset : kCauseOffset + (count - 1) * kCauseStride + 1;
}

struct Rows {
  const char* source;
  const char* target;
  std::vector<double> x;
  std::vector<double> y;
  std::vector<bool> valid;
};

std::vector<uint8_t> pack(const std::vector<bool>& valid) {
  std::vector<uint8_t> bits(bitmap_bytes(valid.size()), 0);
  for (size_t row = 0; row < valid.size(); ++row)
    if (valid[row]) bits[row / 8] |= uint8_t(1u << (row % 8));
  return bits;
}

struct Result {
  std::vector<double> x;
  std::vector<double> y;
  std::vector<uint8_t> status;
  std::vector<uint8_t> causes;
  std::vector<uint8_t> output_validity;
};

cugeo_proj_plan* make_plan(const Rows& rows) {
  cugeo_proj_crs_plan_options options{sizeof(options), rows.source, rows.target, 2, 1, 0, 0, 0};
  cugeo_proj_plan* plan = nullptr;
  cugeo_proj_error error = new_error();
  check(cugeo_proj_plan_create_crs(&options, 0, 0, nullptr,  &plan, &error), error, "plan create");
  return plan;
}

Result host_reference(const cugeo_proj_plan* plan, const Rows& rows, bool validity) {
  const size_t count = rows.x.size();
  std::vector<double> x = rows.x;
  std::vector<double> y = rows.y;
  std::vector<uint8_t> input_bits = pack(rows.valid);
  Result result{std::vector<double>(count), std::vector<double>(count),
                std::vector<uint8_t>(count), std::vector<uint8_t>(count),
                std::vector<uint8_t>(bitmap_bytes(count), 0)};
  cugeo_proj_bitmap input{sizeof(cugeo_proj_bitmap), 0, input_bits.data(), input_bits.size(), 0,
                          count};
  cugeo_proj_bitmap output{sizeof(cugeo_proj_bitmap), 0, result.output_validity.data(),
                           result.output_validity.size(), 0, count};
  cugeo_proj_status_buffer causes =
      statuses(result.causes.data(), count, 0, 1, count);
  cugeo_proj_transform_io io{sizeof(io),
                             0,
                             contiguous(x.data(), count),
                             contiguous(y.data(), count),
                             contiguous(result.x.data(), count),
                             contiguous(result.y.data(), count),
                             validity ? &input : nullptr,
                             validity ? &output : nullptr,
                             statuses(result.status.data(), count, 0, 1, count),
                             &causes};
  cugeo_proj_error error = new_error();
  check(cugeo_proj_transform_host(plan, &io, 0, 0, nullptr,  &error), error, "host reference");
  if (!validity) result.output_validity.clear();
  return result;
}

struct Device {
  size_t count = 0;
  double* x = nullptr;
  double* y = nullptr;
  double* out_x = nullptr;
  double* out_y = nullptr;
  uint8_t* status = nullptr;
  uint8_t* causes = nullptr;
  uint8_t* input_bits = nullptr;
  uint8_t* output_bits = nullptr;
  cugeo_proj_bitmap input{};
  cugeo_proj_bitmap output{};

  Device(const Rows& rows) : count(rows.x.size()) {
    const size_t bytes = count * sizeof(double);
    check_cuda(cudaMalloc(&x, bytes), "allocate x");
    check_cuda(cudaMalloc(&y, bytes), "allocate y");
    check_cuda(cudaMalloc(&out_x, bytes), "allocate out x");
    check_cuda(cudaMalloc(&out_y, bytes), "allocate out y");
    check_cuda(cudaMalloc(&status, count), "allocate status");
    check_cuda(cudaMalloc(&causes, strided_extent(count)), "allocate causes");
    check_cuda(cudaMalloc(&input_bits, bitmap_bytes(count)), "allocate input bits");
    check_cuda(cudaMalloc(&output_bits, bitmap_bytes(count)), "allocate output bits");
    check_cuda(cudaMemcpy(x, rows.x.data(), bytes, cudaMemcpyHostToDevice), "upload x");
    check_cuda(cudaMemcpy(y, rows.y.data(), bytes, cudaMemcpyHostToDevice), "upload y");
    const std::vector<uint8_t> bits = pack(rows.valid);
    check_cuda(cudaMemcpy(input_bits, bits.data(), bits.size(), cudaMemcpyHostToDevice),
               "upload input bits");
    cugeo_proj_test::complete_device_writes("complete uploads");
    input = cugeo_proj_bitmap{sizeof(cugeo_proj_bitmap), 0, input_bits, bitmap_bytes(count), 0,
                              count};
    output = cugeo_proj_bitmap{sizeof(cugeo_proj_bitmap), 0, output_bits, bitmap_bytes(count), 0,
                               count};
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() {
    for (void* pointer : {static_cast<void*>(x), static_cast<void*>(y),
                          static_cast<void*>(out_x), static_cast<void*>(out_y),
                          static_cast<void*>(status), static_cast<void*>(causes),
                          static_cast<void*>(input_bits), static_cast<void*>(output_bits)})
      cudaFree(pointer);
  }

  cugeo_proj_transform_io io(bool validity, cugeo_proj_status_buffer* failure_causes) {
    return cugeo_proj_transform_io{sizeof(cugeo_proj_transform_io),
                                   0,
                                   contiguous(x, count),
                                   contiguous(y, count),
                                   contiguous(out_x, count),
                                   contiguous(out_y, count),
                                   validity ? &input : nullptr,
                                   validity ? &output : nullptr,
                                   statuses(status, count, 0, 1, count),
                                   failure_causes};
  }

  void fill(uint8_t value) {
    check_cuda(cudaMemset(out_x, value, count * sizeof(double)), "fill out x");
    check_cuda(cudaMemset(out_y, value, count * sizeof(double)), "fill out y");
    check_cuda(cudaMemset(status, value, count), "fill status");
    check_cuda(cudaMemset(causes, value, strided_extent(count)), "fill causes");
    check_cuda(cudaMemset(output_bits, value, bitmap_bytes(count)), "fill output bits");
    // The fills run on the legacy stream, which a non-blocking stream does not
    // wait for.
    check_cuda(cudaDeviceSynchronize(), "complete fills");
  }

  // Every output byte, including the whole cause allocation.
  std::vector<uint8_t> snapshot() const {
    const size_t bytes = count * sizeof(double);
    const size_t bits = bitmap_bytes(count);
    std::vector<uint8_t> all(2 * bytes + count + strided_extent(count) + bits);
    uint8_t* cursor = all.data();
    check_cuda(cudaMemcpy(cursor, out_x, bytes, cudaMemcpyDeviceToHost), "read out x");
    check_cuda(cudaMemcpy(cursor += bytes, out_y, bytes, cudaMemcpyDeviceToHost), "read out y");
    check_cuda(cudaMemcpy(cursor += bytes, status, count, cudaMemcpyDeviceToHost), "read status");
    check_cuda(cudaMemcpy(cursor += count, causes, strided_extent(count), cudaMemcpyDeviceToHost),
               "read causes");
    check_cuda(cudaMemcpy(cursor + strided_extent(count), output_bits, bits,
                          cudaMemcpyDeviceToHost),
               "read output bits");
    return all;
  }

  Result read(bool validity, size_t cause_offset, size_t cause_stride) const {
    Result result{std::vector<double>(count), std::vector<double>(count),
                  std::vector<uint8_t>(count), std::vector<uint8_t>(count),
                  std::vector<uint8_t>(validity ? bitmap_bytes(count) : 0)};
    check_cuda(cudaMemcpy(result.x.data(), out_x, count * sizeof(double), cudaMemcpyDeviceToHost),
               "read out x");
    check_cuda(cudaMemcpy(result.y.data(), out_y, count * sizeof(double), cudaMemcpyDeviceToHost),
               "read out y");
    check_cuda(cudaMemcpy(result.status.data(), status, count, cudaMemcpyDeviceToHost),
               "read status");
    std::vector<uint8_t> raw(strided_extent(count));
    check_cuda(cudaMemcpy(raw.data(), causes, raw.size(), cudaMemcpyDeviceToHost), "read causes");
    for (size_t row = 0; row < count; ++row)
      result.causes[row] = raw[cause_offset + row * cause_stride];
    for (size_t index = 0; index < raw.size(); ++index) {
      const bool slot = index >= cause_offset && (index - cause_offset) % cause_stride == 0 &&
                        (index - cause_offset) / cause_stride < count;
      if (!slot && raw[index] != kGuard) fail("cause guard", "a byte between slots changed");
    }
    if (validity)
      check_cuda(cudaMemcpy(result.output_validity.data(), output_bits,
                            result.output_validity.size(), cudaMemcpyDeviceToHost),
                 "read output bits");
    return result;
  }
};

void run(const cugeo_proj_prepared* prepared, cugeo_proj_workspace* workspace,
         const cugeo_proj_transform_io& io, cudaStream_t stream, const char* where) {
  cugeo_proj_execution* execution = nullptr;
  cugeo_proj_error error = new_error();
  check(cugeo_proj_enqueue(prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream),
                           &execution, &error),
        error, where);
  check(cugeo_proj_execution_wait(execution, &error), error, where);
  cugeo_proj_execution_release(execution);
}

bool same_bits(const std::vector<double>& left, const std::vector<double>& right) {
  return left.size() == right.size() &&
         std::memcmp(left.data(), right.data(), left.size() * sizeof(double)) == 0;
}

void compare_causes(const Result& expected, const Result& actual, const char* where) {
  if (actual.status != expected.status) fail(where, "device status differs from host status");
  if (actual.causes != expected.causes) fail(where, "device causes differ from host causes");
}

void require_statuses(const Result& host, const char* where) {
  bool seen[4] = {false, false, false, false};
  for (uint8_t value : host.status)
    if (value < 4) seen[value] = true;
  if (!(seen[CUGEO_PROJ_ROW_OK] && seen[CUGEO_PROJ_ROW_NULL_INPUT] &&
        seen[CUGEO_PROJ_ROW_INVALID_INPUT] && seen[CUGEO_PROJ_ROW_OUT_OF_DOMAIN]))
    fail(where, "the rows do not cover OK, NULL, INVALID and OUT_OF_DOMAIN");
}

void expect_rejected(cugeo_proj_error_code expected, const cugeo_proj_prepared* prepared,
                     cugeo_proj_workspace* workspace, const cugeo_proj_transform_io& io,
                     Device& device, cudaStream_t stream, const char* where) {
  device.fill(kSentinel);
  const std::vector<uint8_t> before = device.snapshot();
  cugeo_proj_execution* execution = nullptr;
  cugeo_proj_error error = new_error();
  const cugeo_proj_error_code result = cugeo_proj_enqueue(
      prepared, workspace, &io, reinterpret_cast<uintptr_t>(stream), &execution, &error);
  if (result != expected) {
    std::fprintf(stderr, "%s: expected code %u, got %u: %s\n", where, unsigned(expected),
                 unsigned(result), error.message);
    std::exit(1);
  }
  if (execution != nullptr) fail(where, "a rejected enqueue returned an execution");
  check_cuda(cudaStreamSynchronize(stream), "synchronize after rejection");
  if (device.snapshot() != before) fail(where, "a rejected enqueue changed an output");
}

void violations(const cugeo_proj_prepared* prepared, cugeo_proj_workspace* workspace,
                Device& device, CUcontext primary, CUdevice cuda_device, cudaStream_t stream,
                const char* label) {
  const size_t count = device.count;
  char where[160];
  auto rejected = [&](cugeo_proj_error_code code, cugeo_proj_status_buffer causes,
                      const char* what) {
    cugeo_proj_transform_io io = device.io(true, &causes);
    std::snprintf(where, sizeof(where), "%s: %s", label, what);
    expect_rejected(code, prepared, workspace, io, device, stream, where);
  };
  const cugeo_proj_status_buffer valid =
      statuses(device.causes, strided_extent(count), kCauseOffset, kCauseStride, count);

  cugeo_proj_status_buffer causes = valid;
  causes.abi_size -= 1;
  rejected(CUGEO_PROJ_INVALID_ARGUMENT, causes, "cause abi_size");
  causes = valid;
  causes.reserved = 1;
  rejected(CUGEO_PROJ_INVALID_ARGUMENT, causes, "cause reserved field");
  causes = valid;
  causes.count = count - 1;
  rejected(CUGEO_PROJ_INVALID_ARGUMENT, causes, "cause count");
  causes = valid;
  causes.extent_bytes -= 1;
  rejected(CUGEO_PROJ_BUFFER_ERROR, causes, "cause extent");
  causes = valid;
  causes.stride_bytes = 0;
  rejected(CUGEO_PROJ_BUFFER_ERROR, causes, "cause stride");
  causes = valid;
  causes.data = nullptr;
  rejected(CUGEO_PROJ_BUFFER_ERROR, causes, "null cause data");
  rejected(CUGEO_PROJ_BUFFER_ERROR, statuses(device.status, count, 0, 1, count),
           "causes alias status");
  rejected(CUGEO_PROJ_BUFFER_ERROR,
           statuses(reinterpret_cast<uint8_t*>(device.x), count * sizeof(double), 0, 1, count),
           "causes alias input x");
  rejected(CUGEO_PROJ_BUFFER_ERROR,
           statuses(reinterpret_cast<uint8_t*>(device.out_y), count * sizeof(double), 0, 1,
                    count),
           "causes alias output y");
  rejected(CUGEO_PROJ_BUFFER_ERROR,
           statuses(device.output_bits, bitmap_bytes(count), 0, 1, count),
           "causes alias output validity");
  const cugeo_proj_bitmap input = device.input;
  device.input.data = device.causes + kCauseOffset;
  rejected(CUGEO_PROJ_BUFFER_ERROR, valid, "causes alias input validity");
  device.input = input;

  if (cuda_api_error_probe("enqueue of a host cause pointer")) {
    std::vector<uint8_t> host(count, kSentinel);
    rejected(CUGEO_PROJ_CUDA_ERROR, statuses(host.data(), count, 0, 1, count),
             "host cause pointer");
    for (uint8_t value : host)
      if (value != kSentinel) fail(label, "a rejected enqueue wrote host causes");
  }

  CUcontext secondary = nullptr;
  check_driver(cuCtxCreate(&secondary, nullptr, CU_CTX_SCHED_AUTO, cuda_device),
               "create second context");
  uint8_t* foreign = nullptr;
  check_cuda(cudaMalloc(&foreign, count), "allocate foreign causes");
  check_driver(cuCtxSetCurrent(primary), "restore primary context");
  rejected(CUGEO_PROJ_CUDA_ERROR, statuses(foreign, count, 0, 1, count),
           "cause pointer from another context");
  check_driver(cuCtxSetCurrent(secondary), "select second context");
  check_cuda(cudaFree(foreign), "free foreign causes");
  check_driver(cuCtxDestroy(secondary), "destroy second context");
  check_driver(cuCtxSetCurrent(primary), "restore primary context");
}

void run_case(const Rows& rows, CUcontext context, CUdevice cuda_device, cudaStream_t stream,
              bool reject) {
  char where[160];
  const size_t count = rows.x.size();
  cugeo_proj_plan* plan = make_plan(rows);
  cugeo_proj_prepared* prepared = nullptr;
  cugeo_proj_workspace* workspace = nullptr;
  cugeo_proj_error error = new_error();
  check(cugeo_proj_prepare_cuda(plan, reinterpret_cast<uintptr_t>(context), nullptr, 0, 0, nullptr,  &prepared, &error),
        error, "prepare");
  check(cugeo_proj_workspace_create_for_count(prepared, count, 0, 0, nullptr,  &workspace, &error), error,
        "workspace");
  Device device(rows);

  for (bool validity : {true, false}) {
    std::snprintf(where, sizeof(where), "%s -> %s, %s", rows.source, rows.target,
                  validity ? "validity" : "no validity");
    const Result host = host_reference(plan, rows, validity);
    if (validity) require_statuses(host, where);

    cugeo_proj_status_buffer contiguous = statuses(device.causes, count, 0, 1, count);
    device.fill(kGuard);
    run(prepared, workspace, device.io(validity, &contiguous), stream, where);
    const Result with_causes = device.read(validity, 0, 1);
    compare_causes(host, with_causes, where);

    device.fill(kGuard);
    run(prepared, workspace, device.io(validity, nullptr), stream, where);
    const Result without = device.read(validity, 0, 1);
    if (!same_bits(without.x, with_causes.x) || !same_bits(without.y, with_causes.y) ||
        without.status != with_causes.status ||
        without.output_validity != with_causes.output_validity)
      fail(where, "requesting causes changed the outputs");
    for (uint8_t value : without.causes)
      if (value != kGuard) fail(where, "an omitted cause buffer was written");

    cugeo_proj_status_buffer strided =
        statuses(device.causes, strided_extent(count), kCauseOffset, kCauseStride, count);
    device.fill(kGuard);
    run(prepared, workspace, device.io(validity, &strided), stream, where);
    const Result strided_result = device.read(validity, kCauseOffset, kCauseStride);
    compare_causes(host, strided_result, where);
    if (!same_bits(strided_result.x, with_causes.x) ||
        !same_bits(strided_result.y, with_causes.y))
      fail(where, "strided causes changed the outputs");
  }
  if (reject) {
    std::snprintf(where, sizeof(where), "%s -> %s", rows.source, rows.target);
    violations(prepared, workspace, device, context, cuda_device, stream, where);
  }

  cugeo_proj_workspace_release(workspace);
  cugeo_proj_prepared_release(prepared);
  cugeo_proj_plan_release(plan);
}

Rows many_rows() {
  Rows rows{"EPSG:4326", "EPSG:32631", {}, {}, {}};
  for (size_t row = 0; row < 1031; ++row) {
    rows.x.push_back(row % 13 == 0 ? NAN : (row % 13 == 1 ? 1e300 : -12.0 + 0.03 * double(row)));
    rows.y.push_back(-88.0 + 0.17 * double(row));
    rows.valid.push_back(row % 7 != 0);
  }
  return rows;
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
  check_driver(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
  check_driver(cuCtxSetCurrent(context), "set primary context");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

  const std::vector<bool> valid{true, false, true, true, true, true};
  const Rows cases[] = {
      {"EPSG:4326", "EPSG:32631", {3.0, 3.0, NAN, 3.0, 0.5, 179.0},
       {50.0, 50.0, 50.0, 91.0, 0.0, 0.0}, valid},
      {"EPSG:32631", "EPSG:4326", {500000.0, 500000.0, 500000.0, 1e300, 400000.0, 600000.0},
       {5500000.0, 5500000.0, INFINITY, 1.0e9, 0.0, 4000000.0}, valid},
      {"EPSG:4326", "EPSG:3857", {3.0, 3.0, NAN, 3.0, -179.0, 10.0},
       {50.0, 50.0, 50.0, 89.0, 0.0, 86.0}, valid},
      {"EPSG:32631", "EPSG:3857", {500000.0, 500000.0, NAN, 1e300, 400000.0, 600000.0},
       {5500000.0, 5500000.0, 0.0, 1.0e9, 0.0, 4000000.0}, valid},
  };
  for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
    const bool direct_or_composed = index == 0 || index == 3;
    run_case(cases[index], context, device, stream, direct_or_composed);
  }
  run_case(many_rows(), context, device, stream, false);

  check_cuda(cudaStreamDestroy(stream), "destroy stream");
  check_driver(cuDevicePrimaryCtxRelease(device), "release primary context");
  std::puts(
      "PASS: CUDA two-dimensional row causes match host causes for UTM forward and inverse, "
      "cylindrical, composed and multi-block rows, with and without validity, contiguous and "
      "strided; omitted causes leave outputs bit-identical; cause descriptor violations fail "
      "before launch with outputs unchanged");
  return 0;
}
