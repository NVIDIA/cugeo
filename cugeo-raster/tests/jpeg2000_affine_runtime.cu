// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Focused same-stream direct-nvJPEG2000 plus affine runtime oracle. On demand:
// the gpu lane of tools/test-architecture.sh runs it through
// tools/test-jpeg2000-affine.sh, and no CI job runs that lane.
#include "cugeo/raster/raster.h"
#include "jpeg2000_test_pool.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>


struct AvailabilityOutput {
  cugeo_raster_jpeg2000_batch_availability *value = nullptr;
  auto address() { return &value; }
  ~AvailabilityOutput() {
    if (cugeo_raster_jpeg2000_batch_availability_close_v1(&value, nullptr) != 0) std::abort();
  }
};

namespace {

[[noreturn]] void fail(const char *where, const std::string &detail) {
  std::fprintf(stderr, "%s: %s\n", where, detail.c_str());
  std::exit(1);
}

void cuda_ok(cudaError_t status, const char *where) {
  if (status != cudaSuccess) fail(where, cudaGetErrorString(status));
}

void ok(cugeo_raster_error_code status, const cugeo_raster_error &error,
        const char *where) {
  if (status != CUGEO_RASTER_SUCCESS)
    fail(where, error.message[0] ? error.message : "cugeo-raster failure");
}

cugeo_raster_error fresh_error() {
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  return error;
}

std::vector<uint8_t> read_bytes(const char *path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) fail("open", path);
  const auto end = input.tellg();
  if (end < 0) fail("size", path);
  std::vector<uint8_t> bytes(static_cast<size_t>(end));
  input.seekg(0);
  if (!bytes.empty() &&
      !input.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
    fail("read", path);
  return bytes;
}

void CUDART_CB hold_stream(void *data) {
  auto &released = *static_cast<std::atomic<bool> *>(data);
  while (!released.load()) std::this_thread::yield();
}

cugeo_raster_jpeg2000_affine_options_v1 options(uintptr_t context,
                                             uintptr_t stream,
                                             uint64_t compressed_bytes) {
  cugeo_raster_jpeg2000_affine_options_v1 value{};
  value.abi_size = sizeof(value);
  value.decoder.abi_size = sizeof(value.decoder);
  value.decoder.backend_policy = CUGEO_RASTER_JPEG2000_BACKEND_DIRECT_NVJPEG2000;
  value.decoder.device_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_UNKNOWN;
  value.decoder.pinned_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_UNKNOWN;
  value.decoder.context = context;
  value.decoder.stream = stream;
  value.decoder.max_compressed_bytes = compressed_bytes;
  value.warp.abi_size = sizeof(value.warp);
  value.warp.source_width = 130;
  value.warp.source_height = 98;
  value.warp.destination_width = 7;
  value.warp.destination_height = 5;
  value.warp.bands = 4;
  value.warp.dtype = CUGEO_RASTER_UINT8;
  value.warp.interpolation = CUGEO_RASTER_BILINEAR;
  value.warp.destination_to_source[0] = 2.5;
  value.warp.destination_to_source[1] = 2.0;
  value.warp.destination_to_source[3] = 4.5;
  value.warp.destination_to_source[5] = 2.0;
  value.warp.output_fill = 7.0;
  return value;
}

cugeo_raster_raster allocate_raster(size_t width, size_t height, size_t bands,
                                cugeo_raster_dtype dtype, void **allocation,
                                size_t *pitch) {
  const size_t sample_bytes = dtype == CUGEO_RASTER_UINT16 ? 2 : 1;
  cuda_ok(cudaMallocPitch(allocation, pitch, width * bands * sample_bytes,
                          height),
          "allocate raster");
  cugeo_raster_raster raster{};
  raster.abi_size = sizeof(raster);
  raster.dtype = dtype;
  raster.data = *allocation;
  raster.extent_bytes = *pitch * height;
  raster.width = width;
  raster.height = height;
  raster.bands = bands;
  raster.row_stride_bytes = *pitch;
  raster.pixel_stride_bytes = bands * sample_bytes;
  raster.band_stride_bytes = sample_bytes;
  return raster;
}

void run_bilinear_oracle(cugeo_raster_jpeg2000_source *source,
                         const cugeo_raster_jpeg2000_affine_options_v1 &requested,
                         cudaStream_t stream, bool expect_capacity = false) {
  cugeo_raster_jpeg2000_affine_prepare_receipt_v1 prepared_receipt{};
  prepared_receipt.abi_size = sizeof(prepared_receipt);
  cugeo_raster_jpeg2000_affine_prepared *prepared = nullptr;
  auto error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_prepare_device_v1(
         source, &requested, &prepared, &prepared_receipt, &error),
     error, "prepare JPEG2000 affine");
  if (!prepared || prepared_receipt.decode_required != 1 ||
      prepared_receipt.discard_levels != 0 ||
      prepared_receipt.scratch.width != 14 ||
      prepared_receipt.scratch.height != 10 ||
      prepared_receipt.scratch.bands != 4 ||
      prepared_receipt.decoder.retained_compressed_bytes == 0 ||
      prepared_receipt.allocator_calls_may_block_host != 1 ||
      prepared_receipt.allocator_calls_may_synchronize_device != 1)
    fail("prepare receipt", "ROI/snapshot/allocator contract drifted");

  void *scratch_pointer = nullptr;
  size_t scratch_pitch = 0;
  auto scratch = allocate_raster(
      prepared_receipt.scratch.width, prepared_receipt.scratch.height, 4,
      CUGEO_RASTER_UINT8, &scratch_pointer, &scratch_pitch);
  void *destination_pointer = nullptr;
  size_t destination_pitch = 0;
  auto destination = allocate_raster(7, 5, 4, CUGEO_RASTER_UINT8,
                                     &destination_pointer, &destination_pitch);
  uint8_t *status = nullptr;
  uint8_t *validity = nullptr;
  cuda_ok(cudaMalloc(reinterpret_cast<void **>(&status), 35), "allocate status");
  cuda_ok(cudaMalloc(reinterpret_cast<void **>(&validity), 5),
          "allocate validity");
  cuda_ok(cudaMemsetAsync(destination_pointer, 0xa5,
                          destination_pitch * 5, stream),
          "poison destination");
  cuda_ok(cudaMemsetAsync(status, 0xff, 35, stream), "poison status");
  cuda_ok(cudaMemsetAsync(validity, 0xa0, 5, stream), "poison validity");
  cuda_ok(cudaStreamSynchronize(stream), "finish poison");

  cugeo_raster_decode_sampling_io io{};
  io.abi_size = sizeof(io);
  io.decode_scratch = scratch;
  io.destination = destination;
  io.status = status;
  io.status_bytes = 35;
  io.destination_validity = validity;
  io.destination_validity_bytes = 5;

  // Invalid extents fail before submission without draining earlier caller work.
  cudaEvent_t queued = nullptr;
  std::atomic<bool> released{false};
  cuda_ok(cudaEventCreateWithFlags(&queued, cudaEventDisableTiming),
          "create queued event");
  cuda_ok(cudaLaunchHostFunc(stream, hold_stream, &released), "queue host gate");
  cuda_ok(cudaEventRecord(queued, stream), "record queued event");
  auto short_status = io;
  short_status.status_bytes = 34;
  cugeo_raster_jpeg2000_affine_execution_receipt_v1 rejected_receipt{};
  rejected_receipt.abi_size = sizeof(rejected_receipt);
  auto *rejected = reinterpret_cast<cugeo_raster_jpeg2000_affine_execution *>(1);
  error = fresh_error();
  if (cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &short_status, &rejected, AvailabilityOutput{}.address(), &rejected_receipt, &error) !=
          CUGEO_RASTER_BUFFER_ERROR ||
      rejected != nullptr || cudaEventQuery(queued) != cudaErrorNotReady)
    fail("status extent preflight", "expected buffer 3/null without draining caller stream");
  released.store(true);
  cuda_ok(cudaEventSynchronize(queued), "finish queued host gate");
  cuda_ok(cudaEventDestroy(queued), "destroy queued event");

  cugeo_raster_jpeg2000_affine_execution_receipt_v1 receipt{};
  receipt.abi_size = sizeof(receipt);
  cugeo_raster_jpeg2000_affine_execution *execution = nullptr;
  error = fresh_error();
  if (expect_capacity) execution = reinterpret_cast<cugeo_raster_jpeg2000_affine_execution *>(1);
  const auto enqueue_status = cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &io, &execution, AvailabilityOutput{}.address(), &receipt, &error);
  if (expect_capacity) {
    if (enqueue_status != CUGEO_RASTER_RESOURCE_LIMIT || execution != nullptr || receipt.decode_required != 0)
      fail("affine execution capacity", "expected resource 8/null/empty receipt, got " + std::to_string(enqueue_status));
    ok(cugeo_raster_jpeg2000_affine_prepared_close_v1(&prepared, &error), error, "close refused affine");
    cuda_ok(cudaFree(scratch_pointer), "free refused scratch");
    cuda_ok(cudaFree(destination_pointer), "free refused destination");
    cuda_ok(cudaFree(status), "free refused status");
    cuda_ok(cudaFree(validity), "free refused validity");
    return;
  }
  ok(enqueue_status, error, "enqueue JPEG2000 affine");
  if (!execution || receipt.fallback != 0 || receipt.decode_required != 1 ||
      receipt.decoder.source_window_x != 3 ||
      receipt.decoder.source_window_y != 5 ||
      receipt.decoder.source_window_width != 14 ||
      receipt.decoder.source_window_height != 10 ||
      receipt.decoded_pixel_host_round_trip_bytes != 0 ||
      receipt.allocator_calls_may_synchronize_device != 1 ||
      receipt.compute.allocation_count != 0 ||
      receipt.compute.device_to_device_transfer_bytes != 0)
    fail("enqueue receipt", "same-stream/no-copy contract drifted");
  int complete = -1;
  receipt = {};
  receipt.abi_size = sizeof(receipt);
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_execution_query_v1(
         execution, &complete, &receipt, &error),
     error, "query JPEG2000 affine");
  receipt = {};
  receipt.abi_size = sizeof(receipt);
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_execution_wait_v1(execution, &receipt, &error),
     error, "wait JPEG2000 affine");
  if (receipt.completion != 1 || receipt.decoder.device_completion !=
                                     CUGEO_RASTER_JPEG2000_DEVICE_COMPLETE ||
      receipt.public_wait_count != 1 || receipt.compute.output_bytes != 140)
    fail("completion receipt", "one completion did not cover both stages");

  std::vector<uint8_t> output(destination.extent_bytes);
  std::vector<uint8_t> output_status(35);
  std::vector<uint8_t> output_validity(5);
  cuda_ok(cudaMemcpyAsync(output.data(), destination_pointer,
                          destination.extent_bytes, cudaMemcpyDeviceToHost,
                          stream),
          "copy output");
  cuda_ok(cudaMemcpyAsync(output_status.data(), status, 35,
                          cudaMemcpyDeviceToHost, stream),
          "copy status");
  cuda_ok(cudaMemcpyAsync(output_validity.data(), validity, 5,
                          cudaMemcpyDeviceToHost, stream),
          "copy validity");
  cuda_ok(cudaStreamSynchronize(stream), "finish validation copies");
  const auto oracle = read_bytes("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip");
  for (size_t row = 0; row < 5; ++row) {
    for (size_t column = 0; column < 7; ++column) {
      const size_t expected = ((5 + 2 * row) * 130 + (3 + 2 * column)) * 4;
      const size_t actual = row * destination_pitch + column * 4;
      if (!std::equal(oracle.begin() + expected, oracle.begin() + expected + 4,
                      output.begin() + actual))
        fail("pixel oracle", "bilinear exact-center subsample differs");
    }
    if (!std::all_of(output.begin() + row * destination_pitch + 28,
                     output.begin() + (row + 1) * destination_pitch,
                     [](uint8_t value) { return value == 0xa5; }))
      fail("destination padding", "affine overwrote row padding");
  }
  if (!std::all_of(output_status.begin(), output_status.end(),
                   [](uint8_t value) { return value == 0; }) ||
      output_validity != std::vector<uint8_t>({0xff, 0xff, 0xff, 0xff, 0xa7}))
    fail("status oracle", "status/validity output differs");

  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_execution_close_v1(&execution, &error), error,
     "close execution");
  cuda_ok(cudaMemsetAsync(destination_pointer, 0xa5,
                          destination_pitch * 5, stream),
          "repoison destination before close-first execution");
  receipt = {};
  receipt.abi_size = sizeof(receipt);
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &io, &execution, AvailabilityOutput{}.address(), &receipt, &error),
     error, "enqueue close-first JPEG2000 affine");
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_execution_close_v1(&execution, &error), error,
     "close execution before public wait");
  cuda_ok(cudaMemcpy(output.data(), destination_pointer,
                     destination.extent_bytes, cudaMemcpyDeviceToHost),
          "copy close-first output");
  for (size_t row = 0; row < 5; ++row)
    for (size_t column = 0; column < 7; ++column) {
      const size_t expected = ((5 + 2 * row) * 130 + (3 + 2 * column)) * 4;
      const size_t actual = row * destination_pitch + column * 4;
      if (!std::equal(oracle.begin() + expected,
                      oracle.begin() + expected + 4,
                      output.begin() + actual))
        fail("close-first oracle", "close did not cover both stages");
    }
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_prepared_close_v1(&prepared, &error), error,
     "close prepared");
  cuda_ok(cudaFree(validity), "free validity");
  cuda_ok(cudaFree(status), "free status");
  cuda_ok(cudaFree(destination_pointer), "free destination");
  cuda_ok(cudaFree(scratch_pointer), "free scratch");
  std::puts("combined synthetic bilinear/extent/lifetime oracle passed");
}

void run_all_outside(cugeo_raster_jpeg2000_source *source,
                     cugeo_raster_jpeg2000_affine_options_v1 requested,
                     cudaStream_t stream) {
  requested.warp.destination_width = 4;
  requested.warp.destination_height = 3;
  requested.warp.destination_to_source[0] = 1000.0;
  requested.warp.destination_to_source[1] = 1.0;
  requested.warp.destination_to_source[3] = 1000.0;
  requested.warp.destination_to_source[5] = 1.0;
  cugeo_raster_jpeg2000_affine_prepare_receipt_v1 prepare_receipt{};
  prepare_receipt.abi_size = sizeof(prepare_receipt);
  cugeo_raster_jpeg2000_affine_prepared *prepared = nullptr;
  auto error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_prepare_device_v1(
         source, &requested, &prepared, &prepare_receipt, &error),
     error, "prepare all-outside");
  if (prepare_receipt.decode_required != 0 ||
      prepare_receipt.scratch.extent_bytes != 0 ||
      prepare_receipt.scratch.bands != 4)
    fail("all-outside prepare", "decode scratch was not eliminated");
  void *destination_pointer = nullptr;
  size_t destination_pitch = 0;
  auto destination = allocate_raster(4, 3, 4, CUGEO_RASTER_UINT8,
                                     &destination_pointer, &destination_pitch);
  uint8_t *status = nullptr;
  cuda_ok(cudaMalloc(reinterpret_cast<void **>(&status), 12),
          "allocate outside status");
  cugeo_raster_decode_sampling_io io{};
  io.abi_size = sizeof(io);
  io.decode_scratch = prepare_receipt.scratch;
  io.destination = destination;
  io.status = status;
  io.status_bytes = 12;
  cugeo_raster_jpeg2000_affine_execution_receipt_v1 receipt{};
  receipt.abi_size = sizeof(receipt);
  cugeo_raster_jpeg2000_affine_execution *execution = nullptr;
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &io, &execution, AvailabilityOutput{}.address(), &receipt, &error),
     error, "enqueue all-outside");
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_execution_wait_v1(execution, &receipt, &error),
     error, "wait all-outside");
  constexpr size_t logical_row_bytes = 4 * 4;
  std::vector<uint8_t> output(logical_row_bytes * 3);
  std::vector<uint8_t> output_status(12);
  cuda_ok(cudaMemcpy2D(output.data(), logical_row_bytes, destination_pointer,
                       destination_pitch, logical_row_bytes, 3, cudaMemcpyDeviceToHost),
          "copy all-outside output");
  cuda_ok(cudaMemcpy(output_status.data(), status, 12, cudaMemcpyDeviceToHost),
          "copy all-outside status");
  for (size_t row = 0; row < 3; ++row)
    if (!std::all_of(output.begin() + row * logical_row_bytes,
                     output.begin() + row * logical_row_bytes + 16,
                     [](uint8_t value) { return value == 7; }))
      fail("all-outside pixels", "fill value differs");
  if (!std::all_of(output_status.begin(), output_status.end(),
                   [](uint8_t value) { return value == 1; }) ||
      receipt.decode_required != 0 ||
      receipt.decode_scratch_capacity_bytes != 0 ||
      receipt.decoded_pixel_host_round_trip_bytes != 0)
    fail("all-outside receipt", "fill/status/no-decode contract drifted");
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_execution_close_v1(&execution, &error), error,
     "close all-outside execution");
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_affine_prepared_close_v1(&prepared, &error), error,
     "close all-outside prepared");
  cuda_ok(cudaFree(status), "free all-outside status");
  cuda_ok(cudaFree(destination_pointer), "free all-outside destination");
  std::puts("combined all-outside fill oracle passed");
}

}  // namespace

int main() {
  constexpr const char *source_path =
      "tests/data/jpeg2000/raw_u8_c4_tiled.j2k";
  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "create stream");
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
    fail("current context", "CUDA context is unavailable");
  cugeo_raster_jpeg2000_source *source = nullptr;
  auto error = fresh_error();
  ok(cugeo_raster_jpeg2000_source_open_v1(source_path, &source, &error), error,
     "open source");
  std::ifstream input(source_path, std::ios::binary | std::ios::ate);
  const auto compressed_bytes = static_cast<uint64_t>(input.tellg());
  const auto requested = options(reinterpret_cast<uintptr_t>(context),
                                 reinterpret_cast<uintptr_t>(stream),
                                 compressed_bytes);
  for (bool pinned : {false, true}) {
    Jpeg2000TestPool pool(requested.decoder.context, pinned ? 64ULL << 20 : 1, pinned ? 1 : 8ULL << 20);
    auto bounded = requested;
    bounded.decoder.pool = pool.handle;
    if (pinned) { bounded.decoder.pinned_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY; bounded.decoder.pinned_scratch_capacity_bytes = 1; }
    else { bounded.decoder.device_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY; bounded.decoder.device_scratch_capacity_bytes = 1; }
    run_bilinear_oracle(source, bounded, stream, true);
  }
  std::puts("PASS affine device/pinned execution caps: resource 3/null/cleanup");
  run_bilinear_oracle(source, requested, stream);
  run_all_outside(source, requested, stream);
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_source_close_v1(&source, &error), error, "close source");
  cuda_ok(cudaStreamDestroy(stream), "destroy stream");
  std::puts("same-stream JPEG2000 affine synthetic runtime passed");
  return 0;
}
