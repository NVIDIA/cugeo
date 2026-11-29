// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Focused direct-nvJPEG2000 product runtime qualification.
#include "cugeo/raster/raster.h"
#include "jpeg2000_test_pool.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <sys/wait.h>
#include <unistd.h>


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

std::vector<unsigned char> read_bytes(const char *path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) fail("open oracle", path);
  const auto end = input.tellg();
  if (end < 0) fail("size oracle", path);
  std::vector<unsigned char> bytes(static_cast<size_t>(end));
  input.seekg(0);
  if (!bytes.empty() &&
      !input.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
    fail("read oracle", path);
  return bytes;
}

cugeo_raster_error fresh_error() {
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  return error;
}

void CUDART_CB delay_stream(void *) {
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
}

void reject_mismatched_destination(cugeo_raster_jpeg2000_prepared *prepared,
                                   cudaStream_t stream) {
  const struct {
    const char *name;
    size_t width, height, components;
    cugeo_raster_dtype dtype;
    size_t sample_bytes;
  } cases[] = {
      {"width", 64, 49, 4, CUGEO_RASTER_UINT8, 1},
      {"height", 65, 48, 4, CUGEO_RASTER_UINT8, 1},
      {"components", 65, 49, 3, CUGEO_RASTER_UINT8, 1},
      {"dtype", 65, 49, 4, CUGEO_RASTER_UINT16, 2},
  };
  cugeo_raster_jpeg2000_selection_v1 selection{};
  selection.abi_size = sizeof(selection);
  selection.discard_levels = 1;
  for (const auto &test : cases) {
    void *device = nullptr;
    size_t pitch = 0;
    const size_t row_bytes = test.width * test.components * test.sample_bytes;
    cuda_ok(cudaMallocPitch(&device, &pitch, row_bytes, test.height),
            "allocate mismatched destination");
    cuda_ok(cudaMemset2DAsync(device, pitch, 0xa5, pitch, test.height, stream),
            "poison mismatched destination");
    cuda_ok(cudaStreamSynchronize(stream), "finish mismatch initialization");
    cugeo_raster_raster raster{};
    raster.abi_size = sizeof(raster);
    raster.dtype = test.dtype;
    raster.data = device;
    raster.extent_bytes = pitch * test.height;
    raster.width = test.width;
    raster.height = test.height;
    raster.bands = test.components;
    raster.row_stride_bytes = pitch;
    raster.pixel_stride_bytes = test.components * test.sample_bytes;
    raster.band_stride_bytes = test.sample_bytes;
    cugeo_raster_jpeg2000_execution_receipt_v1 receipt{};
    receipt.abi_size = sizeof(receipt);
    auto *execution = reinterpret_cast<cugeo_raster_jpeg2000_execution *>(1);
    auto error = fresh_error();
    const auto status = cugeo_raster_jpeg2000_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &selection, &raster, &execution, AvailabilityOutput{}.address(), &receipt, &error);
    if (status != CUGEO_RASTER_UNSUPPORTED || execution != nullptr ||
        receipt.first_rejection !=
            CUGEO_RASTER_JPEG2000_REJECTION_DESTINATION_MISMATCH)
      fail(test.name, "valid-extent mismatch expected 2/null/DestinationMismatch, got " +
                          std::to_string(status) + "/" +
                          std::to_string(receipt.first_rejection));
    std::vector<unsigned char> actual(raster.extent_bytes);
    cuda_ok(cudaMemcpy2DAsync(actual.data(), pitch, device, pitch, pitch,
                              test.height, cudaMemcpyDeviceToHost, stream),
            "copy mismatched destination");
    cuda_ok(cudaStreamSynchronize(stream), "validate mismatched destination");
    if (!std::all_of(actual.begin(), actual.end(),
                     [](unsigned char value) { return value == 0xa5; }))
      fail(test.name, "semantic preflight changed destination bytes");
    cuda_ok(cudaFree(device), "free mismatched destination");
    std::printf("PASS valid-extent %s mismatch: 2/null/DestinationMismatch/unchanged, pitch=%zu\n",
                test.name, pitch);
  }
}

void reject_reduced_resolution_roi_without_draining(
    cugeo_raster_jpeg2000_prepared *prepared, cudaStream_t stream,
    size_t components, cugeo_raster_dtype dtype, size_t sample_bytes) {
  constexpr size_t width = 13;
  constexpr size_t height = 11;
  const size_t row_bytes = width * components * sample_bytes;
  void *device = nullptr;
  size_t pitch = 0;
  cuda_ok(cudaMallocPitch(&device, &pitch, row_bytes, height),
          "allocate reduced ROI rejection destination");
  if (pitch == row_bytes)
    fail("reduced ROI rejection", "test destination has no pitch padding");
  cuda_ok(cudaMemset2D(device, pitch, 0xa5, pitch, height),
          "poison reduced ROI rejection destination");

  cudaEvent_t queued = nullptr;
  cuda_ok(cudaEventCreateWithFlags(&queued, cudaEventDisableTiming),
          "create pre-existing work event");
  cuda_ok(cudaLaunchHostFunc(stream, delay_stream, nullptr),
          "queue pre-existing caller work");
  cuda_ok(cudaEventRecord(queued, stream), "record pre-existing work event");

  cugeo_raster_raster raster{};
  raster.abi_size = sizeof(raster);
  raster.dtype = dtype;
  raster.data = device;
  raster.extent_bytes = pitch * height;
  raster.width = width;
  raster.height = height;
  raster.bands = components;
  raster.row_stride_bytes = pitch;
  raster.pixel_stride_bytes = components * sample_bytes;
  raster.band_stride_bytes = sample_bytes;
  cugeo_raster_jpeg2000_selection_v1 selection{};
  selection.abi_size = sizeof(selection);
  selection.discard_levels = 1;
  selection.has_window = 1;
  selection.window_x = 1;
  selection.window_y = 2;
  selection.window_width = width;
  selection.window_height = height;
  cugeo_raster_jpeg2000_execution_receipt_v1 receipt{};
  receipt.abi_size = sizeof(receipt);
  auto *execution = reinterpret_cast<cugeo_raster_jpeg2000_execution *>(1);
  auto error = fresh_error();
  if (cugeo_raster_jpeg2000_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &selection, &raster, &execution, AvailabilityOutput{}.address(), &receipt, &error) ==
          CUGEO_RASTER_SUCCESS ||
      execution != nullptr ||
      receipt.first_rejection !=
          CUGEO_RASTER_JPEG2000_REJECTION_RESOLUTION_UNSUPPORTED)
    fail("reduced ROI rejection", "typed preflight rejection was not preserved");
  if (cudaEventQuery(queued) != cudaErrorNotReady)
    fail("reduced ROI rejection", "preflight drained pre-existing stream work");
  cuda_ok(cudaEventSynchronize(queued), "finish pre-existing caller work");
  std::vector<unsigned char> actual(pitch * height);
  cuda_ok(cudaMemcpy2D(actual.data(), pitch, device, pitch, pitch, height,
                       cudaMemcpyDeviceToHost),
          "copy reduced ROI rejection destination");
  if (!std::all_of(actual.begin(), actual.end(),
                   [](unsigned char value) { return value == 0xa5; }))
    fail("reduced ROI rejection", "destination changed during preflight");
  cuda_ok(cudaEventDestroy(queued), "destroy pre-existing work event");
  cuda_ok(cudaFree(device), "free reduced ROI rejection destination");
  std::puts("reduced-resolution ROI preflight preserved destination/stream/owner");
}

cugeo_raster_jpeg2000_execution_receipt_v1 decode_and_check(cugeo_raster_jpeg2000_prepared *prepared,
                      cudaStream_t stream, uint32_t discard, size_t width,
                      size_t height, size_t components,
                      cugeo_raster_dtype dtype, size_t sample_bytes,
                      const char *oracle_path, const char *run_kind,
                      bool has_window = false, size_t window_x = 0,
                      size_t window_y = 0, size_t oracle_full_width = 0,
                      bool close_prepared = false, bool expect_capacity = false,
                      bool tight = false) {
  const auto oracle_source = read_bytes(oracle_path);
  const size_t row_bytes = width * components * sample_bytes;
  std::vector<unsigned char> oracle;
  if (has_window) {
    const size_t oracle_row_bytes = oracle_full_width * components * sample_bytes;
    if (oracle_full_width == 0 || oracle_source.size() % oracle_row_bytes != 0 ||
        window_x + width > oracle_full_width ||
        window_y + height > oracle_source.size() / oracle_row_bytes)
      fail("ROI oracle contract", "window exceeds full-resolution oracle");
    oracle.resize(row_bytes * height);
    for (size_t row = 0; row < height; ++row) {
      const auto source_offset =
          (window_y + row) * oracle_row_bytes +
          window_x * components * sample_bytes;
      std::copy_n(oracle_source.begin() + source_offset, row_bytes,
                  oracle.begin() + row * row_bytes);
    }
  } else {
    oracle = oracle_source;
    if (oracle.size() != row_bytes * height)
      fail("oracle contract", "unexpected oracle length");
  }
  void *device = nullptr;
  size_t pitch = 0;
  if (tight) {
    pitch = row_bytes;
    cuda_ok(cudaMalloc(&device, pitch * height), "allocate tight destination");
  } else {
    cuda_ok(cudaMallocPitch(&device, &pitch, row_bytes, height), "cudaMallocPitch");
  }
  if (has_window && pitch == row_bytes)
    fail("pitched ROI destination", "CUDA did not provide padding for the test width");
  cuda_ok(cudaMemset2DAsync(device, pitch, 0xa5, pitch, height, stream),
          "initialize destination");

  cugeo_raster_raster raster{};
  raster.abi_size = sizeof(raster);
  raster.dtype = dtype;
  raster.data = device;
  raster.extent_bytes = pitch * height;
  raster.width = width;
  raster.height = height;
  raster.bands = components;
  raster.row_stride_bytes = pitch;
  raster.pixel_stride_bytes = components * sample_bytes;
  raster.band_stride_bytes = sample_bytes;
  cugeo_raster_jpeg2000_selection_v1 selection{};
  selection.abi_size = sizeof(selection);
  selection.discard_levels = discard;
  if (has_window) {
    selection.has_window = 1;
    selection.window_x = window_x;
    selection.window_y = window_y;
    selection.window_width = width;
    selection.window_height = height;
  }
  cugeo_raster_jpeg2000_execution_receipt_v1 receipt{};
  receipt.abi_size = sizeof(receipt);
  cugeo_raster_jpeg2000_execution *execution = nullptr;
  auto error = fresh_error();
  if (components > 4 && !expect_capacity) {
    for (unsigned mode = 0; mode < 3; ++mode) {
      auto invalid = raster;
      if (mode == 0) {
        ++invalid.bands;
        invalid.pixel_stride_bytes = invalid.bands;
        invalid.row_stride_bytes = invalid.width * invalid.bands;
        invalid.extent_bytes = invalid.row_stride_bytes * invalid.height;
      }
      if (mode == 1) invalid.extent_bytes = pitch * (height - 1) + row_bytes - 1;
      if (mode == 2) invalid.row_stride_bytes = SIZE_MAX;
      const auto rejected = cugeo_raster_jpeg2000_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &selection, &invalid, &execution, AvailabilityOutput{}.address(), &receipt, &error);
      if (rejected != CUGEO_RASTER_UNSUPPORTED || execution != nullptr ||
          receipt.first_rejection != CUGEO_RASTER_JPEG2000_REJECTION_DESTINATION_MISMATCH)
        fail("component destination preflight", "wrong count/extent/overflow admitted");
      std::vector<unsigned char> untouched(pitch * height);
      cuda_ok(cudaMemcpyAsync(untouched.data(), device, untouched.size(), cudaMemcpyDeviceToHost, stream),
              "copy preflight destination");
      cuda_ok(cudaStreamSynchronize(stream), "observe preflight destination");
      if (!std::all_of(untouched.begin(), untouched.end(), [](unsigned char value) { return value == 0xa5; }))
        fail("component destination preflight", "rejected destination changed");
      receipt = {}; receipt.abi_size = sizeof(receipt); error = fresh_error();
    }
  }
  const auto execution_started = std::chrono::steady_clock::now();
  if (expect_capacity) {
    auto short_destination = raster; short_destination.extent_bytes = row_bytes - 1;
    const auto invalid = cugeo_raster_jpeg2000_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &selection, &short_destination, &execution, AvailabilityOutput{}.address(), &receipt, &error);
    if (invalid != CUGEO_RASTER_UNSUPPORTED || execution != nullptr ||
        receipt.first_rejection != CUGEO_RASTER_JPEG2000_REJECTION_DESTINATION_MISMATCH)
      fail("destination preflight", "short destination lost its semantic rejection");
    receipt = {}; receipt.abi_size = sizeof(receipt); error = fresh_error();
  }
  if (expect_capacity) execution = reinterpret_cast<cugeo_raster_jpeg2000_execution *>(1);
  const auto status = cugeo_raster_jpeg2000_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &selection, &raster, &execution, AvailabilityOutput{}.address(), &receipt, &error);
  if (expect_capacity) {
    if (status != CUGEO_RASTER_RESOURCE_LIMIT || execution != nullptr ||
        receipt.first_rejection != CUGEO_RASTER_JPEG2000_REJECTION_BACKEND_REJECTED)
      fail("execution capacity", "expected resource 8/null/backend receipt, got " + std::to_string(status));
    cuda_ok(cudaFree(device), "free refused execution output");
    return receipt;
  }
  ok(status, error, "enqueue direct JPEG2000");
  if (!execution || receipt.backend_policy !=
                        CUGEO_RASTER_JPEG2000_BACKEND_DIRECT_NVJPEG2000 ||
      receipt.fallback != 0 || receipt.conversion_bytes != 0 ||
      receipt.cugeo_raster_output_allocation_calls != 0 ||
      receipt.discard_levels != discard ||
      receipt.source_window_x != window_x ||
      receipt.source_window_y != window_y ||
      receipt.source_window_width != width ||
      receipt.source_window_height != height)
    fail("enqueue receipt", "direct/no-fallback contract drifted");

  cugeo_raster_jpeg2000_execution *busy = reinterpret_cast<cugeo_raster_jpeg2000_execution *>(1);
  cugeo_raster_jpeg2000_execution_receipt_v1 busy_receipt{};
  busy_receipt.abi_size = sizeof(busy_receipt);
  error = fresh_error();
  if (cugeo_raster_jpeg2000_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &selection, &raster, &busy, AvailabilityOutput{}.address(), &busy_receipt, &error) !=
          CUGEO_RASTER_INVALID_ARGUMENT || busy != nullptr)
    fail("busy admission", "second live execution was accepted");

  if (close_prepared) {
    error = fresh_error();
    ok(cugeo_raster_jpeg2000_prepared_close_v1(&prepared, &error), error,
       "close prepared with launched execution");
    if (prepared != nullptr) fail("prepared close", "slot was not cleared");
  }

  int complete = -1;
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_execution_query_v1(execution, &complete, &error),
     error, "query direct JPEG2000");
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_execution_wait_v1(execution, &error), error,
     "wait direct JPEG2000");
  const auto execution_finished = std::chrono::steady_clock::now();
  receipt = {};
  receipt.abi_size = sizeof(receipt);
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_execution_get_receipt_v1(execution, &receipt, &error),
     error, "execution receipt");
  if (receipt.device_completion != CUGEO_RASTER_JPEG2000_DEVICE_COMPLETE ||
      receipt.logical_output_bytes != oracle.size() ||
      receipt.addressed_output_bytes > receipt.caller_output_capacity_bytes ||
      receipt.device_scratch_allocation_calls == 0 ||
      receipt.device_scratch_high_water_bytes == 0 ||
      receipt.pinned_scratch_allocation_calls == 0 ||
      receipt.pinned_scratch_high_water_bytes == 0)
    fail("completion receipt", "completion/extent/allocator contract drifted");

  std::vector<unsigned char> pitched(pitch * height);
  cuda_ok(cudaMemcpy2DAsync(pitched.data(), pitch, device, pitch, pitch,
                            height, cudaMemcpyDeviceToHost, stream),
          "copy decoded pixels");
  cuda_ok(cudaStreamSynchronize(stream), "validate decoded pixels");
  std::vector<unsigned char> actual(oracle.size());
  for (size_t row = 0; row < height; ++row) {
    const auto *source = pitched.data() + row * pitch;
    std::copy_n(source, row_bytes, actual.data() + row * row_bytes);
    if (!std::all_of(source + row_bytes, source + pitch,
                     [](unsigned char value) { return value == 0xa5; }))
      fail("pitch padding", "decode modified bytes outside logical row");
  }
  if (actual != oracle) fail("pixel oracle", "decoded pixels differ");
  const auto wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           execution_finished - execution_started)
                           .count();
  std::printf(
      "{\"record\":\"execution\",\"discard_levels\":%u,"
      "\"run\":\"%s\",\"width\":%zu,\"height\":%zu,"
      "\"window_x\":%zu,\"window_y\":%zu,\"row_pitch_bytes\":%zu,"
      "\"host_submission_ns\":%llu,\"enqueue_wait_wall_ns\":%lld,"
      "\"exact\":true,\"fallback\":false,"
      "\"cugeo_raster_output_allocation_calls\":%llu,"
      "\"device_scratch_allocation_calls\":%llu,"
      "\"device_scratch_peak_bytes\":%llu,"
      "\"pinned_scratch_allocation_calls\":%llu,"
      "\"pinned_scratch_peak_bytes\":%llu}\n",
      discard, run_kind, width, height, window_x, window_y, pitch,
      static_cast<unsigned long long>(receipt.host_submission_ns),
      static_cast<long long>(wall_ns),
      static_cast<unsigned long long>(receipt.cugeo_raster_output_allocation_calls),
      static_cast<unsigned long long>(receipt.device_scratch_allocation_calls),
      static_cast<unsigned long long>(receipt.device_scratch_high_water_bytes),
      static_cast<unsigned long long>(receipt.pinned_scratch_allocation_calls),
      static_cast<unsigned long long>(receipt.pinned_scratch_high_water_bytes));
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_execution_close_v1(&execution, &error), error,
     "close direct JPEG2000");
  if (execution != nullptr) fail("execution close", "slot was not cleared");
  cuda_ok(cudaFree(device), "cudaFree");
  return receipt;
}

struct PinnedOwner {
  std::atomic<unsigned> references{0};
  static void retain(void *p) { ++static_cast<PinnedOwner *>(p)->references; }
  static void release(void *p) { --static_cast<PinnedOwner *>(p)->references; }
  static cugeo_raster_error_code allocate(void *, uintptr_t, int32_t, uint32_t,
      size_t bytes, size_t, uintptr_t, void **output) {
    const auto status = cudaHostAlloc(output, bytes, cudaHostAllocMapped);
    return status == cudaSuccess ? CUGEO_RASTER_SUCCESS
        : status == cudaErrorMemoryAllocation ? CUGEO_RASTER_RESOURCE_LIMIT : CUGEO_RASTER_CUDA_ERROR;
  }
  static cugeo_raster_error_code free(void *, uintptr_t, int32_t, uint32_t,
      void *pointer, size_t, size_t, uintptr_t) {
    return cudaFreeHost(pointer) == cudaSuccess ? CUGEO_RASTER_SUCCESS : CUGEO_RASTER_CUDA_ERROR;
  }
};

struct FailingFreeOwner {
  std::atomic<unsigned> references{0};
  std::atomic<bool> reject{false};
  size_t rejected_bytes = 0;
  std::mutex mutex;
  std::unordered_map<void *, size_t> live;
  static void retain(void *p) { ++static_cast<FailingFreeOwner *>(p)->references; }
  static void release(void *p) { --static_cast<FailingFreeOwner *>(p)->references; }
  static cugeo_raster_error_code allocate(void *p, uintptr_t, int32_t, uint32_t residency,
      size_t bytes, size_t, uintptr_t, void **output) {
    auto &owner = *static_cast<FailingFreeOwner *>(p);
    std::lock_guard<std::mutex> lock(owner.mutex);
    const auto status = residency == CUGEO_RASTER_RESIDENCY_CUDA_DEVICE
        ? cudaMalloc(output, bytes) : cudaHostAlloc(output, bytes, cudaHostAllocMapped);
    if (status != cudaSuccess) return status == cudaErrorMemoryAllocation
        ? CUGEO_RASTER_RESOURCE_LIMIT : CUGEO_RASTER_CUDA_ERROR;
    owner.live.emplace(*output, bytes);
    return CUGEO_RASTER_SUCCESS;
  }
  static cugeo_raster_error_code free(void *p, uintptr_t, int32_t, uint32_t residency,
      void *pointer, size_t bytes, size_t, uintptr_t) {
    auto &owner = *static_cast<FailingFreeOwner *>(p);
    std::lock_guard<std::mutex> lock(owner.mutex);
    const auto allocation = owner.live.find(pointer);
    if (allocation == owner.live.end() || allocation->second != bytes)
      return CUGEO_RASTER_INVALID_ARGUMENT;
    if (owner.reject.exchange(false)) {
      owner.rejected_bytes = bytes;
      return CUGEO_RASTER_CUDA_ERROR;
    }
    const auto status = residency == CUGEO_RASTER_RESIDENCY_CUDA_DEVICE
        ? cudaFree(pointer) : cudaFreeHost(pointer);
    if (status != cudaSuccess) return CUGEO_RASTER_CUDA_ERROR;
    owner.live.erase(allocation);
    return CUGEO_RASTER_SUCCESS;
  }
};

void consuming_close(cugeo_raster_jpeg2000_source *source,
                     const cugeo_raster_jpeg2000_prepare_options_v1 &options,
                     cudaStream_t stream) {
  // The SDK consumes a decode state even when its free callback fails.
  const auto expected = read_bytes("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip");
  for (unsigned failing_side : {0U, 1U}) for (bool last_execution : {false, true}) {
    FailingFreeOwner providers[2];
    cugeo_raster_memory_resource *resources[2]{};
    auto error = fresh_error();
    for (unsigned side = 0; side < 2; ++side) {
      cugeo_raster_memory_resource_options_v1 config{};
      config.abi_size = sizeof(config);
      config.kind = CUGEO_RASTER_MEMORY_RESOURCE_CALLBACK;
      config.residency = side == 0 ? CUGEO_RASTER_RESIDENCY_CUDA_DEVICE : CUGEO_RASTER_RESIDENCY_PINNED_HOST;
      config.cuda_context = options.context;
      config.guaranteed_alignment_bytes = 256;
      config.hard_capacity_bytes = 64 << 20;
      config.record_capacity = 64;
      cugeo_raster_memory_callbacks_v1 callbacks{};
      callbacks.abi_size = sizeof(callbacks); callbacks.owner = &providers[side];
      callbacks.retain = FailingFreeOwner::retain; callbacks.release = FailingFreeOwner::release;
      callbacks.allocate = FailingFreeOwner::allocate; callbacks.free = FailingFreeOwner::free;
      ok(cugeo_raster_memory_resource_create_callbacks_v1(&config, &callbacks, &resources[side], &error),
         error, "create failing-free resource");
    }
    Jpeg2000TestPool pool(options.context, resources[0], resources[1]);
    auto configured = options; configured.pool = pool.handle;
    cugeo_raster_jpeg2000_prepared *prepared = nullptr;
    cugeo_raster_jpeg2000_prepare_receipt_v1 preparation{}; preparation.abi_size = sizeof(preparation);
    ok(cugeo_raster_jpeg2000_prepare_device_v1(source, &configured, resources[0], resources[1],
        &prepared, &preparation, &error), error, "prepare consuming destroy");
    void *output = nullptr;
    cuda_ok(cudaMalloc(&output, expected.size()), "allocate consuming-destroy output");
    cugeo_raster_raster raster{};
    raster.abi_size = sizeof(raster); raster.dtype = CUGEO_RASTER_UINT8;
    raster.data = output; raster.extent_bytes = expected.size();
    raster.width = 130; raster.height = 98; raster.bands = 4;
    raster.row_stride_bytes = 130 * 4; raster.pixel_stride_bytes = 4; raster.band_stride_bytes = 1;
    cugeo_raster_jpeg2000_selection_v1 selection{}; selection.abi_size = sizeof(selection);
    cugeo_raster_jpeg2000_execution_receipt_v1 receipt{}; receipt.abi_size = sizeof(receipt);
    cugeo_raster_jpeg2000_execution *execution = nullptr;
    ok(cugeo_raster_jpeg2000_prepared_enqueue_v1(prepared, reinterpret_cast<uintptr_t>(stream), &selection, &raster, &execution, AvailabilityOutput{}.address(), &receipt, &error), error, "enqueue consuming destroy");
    if (last_execution)
      ok(cugeo_raster_jpeg2000_prepared_close_v1(&prepared, &error), error, "close preparation before execution");
    ok(cugeo_raster_jpeg2000_execution_wait_v1(execution, &error), error, "wait consuming destroy");
    std::vector<unsigned char> actual(expected.size());
    cuda_ok(cudaMemcpyAsync(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost, stream), "copy consuming-destroy pixels");
    cuda_ok(cudaStreamSynchronize(stream), "observe consuming-destroy pixels");
    if (actual != expected) fail("consuming destroy", "pixels differ from GDAL 3.8.4");
    if (!last_execution)
      ok(cugeo_raster_jpeg2000_execution_close_v1(&execution, &error), error, "return idle decode state");
    if (last_execution)
      ok(cugeo_raster_jpeg2000_execution_close_v1(&execution, &error), error, "release execution reference");
    else
      ok(cugeo_raster_jpeg2000_prepared_close_v1(&prepared, &error), error, "release preparation reference");
    providers[failing_side].reject.store(true);
    const auto status = cugeo_raster_jpeg2000_pool_trim_v1(pool.handle, &error);
    if (status != CUGEO_RASTER_IO_ERROR || error.code != CUGEO_RASTER_IO_ERROR ||
        !pool.handle || providers[failing_side].rejected_bytes == 0)
      fail("consuming destroy", "cleanup error lost its type, owner or provider failure");
    cugeo_raster_memory_resource_info_v1 info{}; info.abi_size = sizeof(info);
    cuda_ok(cudaStreamSynchronize(nullptr), "observe SDK frees");
    ok(cugeo_raster_memory_resource_get_info_v1(resources[failing_side], &info, &error), error, "failed-free charge");
    if (info.current_bytes < providers[failing_side].rejected_bytes)
      fail("consuming destroy", "failed free lost its resource charge");
    if (cugeo_raster_memory_resource_close_v1(&resources[1 - failing_side], &error) != CUGEO_RASTER_BUFFER_ERROR)
      fail("consuming destroy", "failed parent close released remaining resource owners");
    ok(cugeo_raster_jpeg2000_pool_trim_v1(pool.handle, &error), error, "retry consumed SDK state trim");
    pool.close();
    ok(cugeo_raster_memory_resource_close_v1(&resources[1 - failing_side], &error), error, "close remaining resource");
    if (cugeo_raster_memory_resource_close_v1(&resources[failing_side], &error) != CUGEO_RASTER_BUFFER_ERROR)
      fail("consuming destroy", "unfreed provider allocation lost its charge after retry");
    cugeo_raster_memory_resource_release(resources[failing_side]);
    for (const auto &provider : providers)
      if (provider.references.load() != 0 || !provider.live.empty())
        fail("consuming destroy", "final resource teardown lost or double-freed backing storage");
    cuda_ok(cudaFree(output), "free consuming-destroy output");
  }
  std::puts("PASS public consuming SDK destroy: typed first error, close retry, retained charges and final cleanup");
}

void resource_scalar(cugeo_raster_jpeg2000_source *source,
                     cugeo_raster_jpeg2000_prepare_options_v1 options,
                     cudaStream_t stream, uint64_t width, uint64_t height,
                     uint32_t count, const char *oracle) {
  for (unsigned shape = 0; shape < 6; ++shape) {
    const bool failure = shape >= 4;
    const uint64_t caps[2] = {shape == 4 ? 1U : 64U * 1024 * 1024,
                               shape == 5 ? 1U : 4U * 1024 * 1024};
    PinnedOwner pinned;
    cugeo_raster_memory_resource *resources[2]{};
    auto error = fresh_error();
    for (unsigned side = 0; side != 2; ++side) {
      cugeo_raster_memory_resource_options_v1 config{};
      config.abi_size = sizeof(config);
      config.kind = side == 0 ? CUGEO_RASTER_MEMORY_RESOURCE_CUDA_ASYNC_POOL : CUGEO_RASTER_MEMORY_RESOURCE_CALLBACK;
      config.residency = side == 0 ? CUGEO_RASTER_RESIDENCY_CUDA_DEVICE : CUGEO_RASTER_RESIDENCY_PINNED_HOST;
      config.cuda_context = options.context;
      config.device_ordinal = 0;
      config.guaranteed_alignment_bytes = 256;
      config.hard_capacity_bytes = caps[side];
      config.record_capacity = 64;
      if (side == 0) {
        ok(cugeo_raster_memory_resource_create_cuda_async_pool_v1(&config, &resources[side], &error),
           error, "create scalar device scratch pool");
      } else {
        cugeo_raster_memory_callbacks_v1 callbacks{};
        callbacks.abi_size = sizeof(callbacks); callbacks.owner = &pinned;
        callbacks.retain = PinnedOwner::retain; callbacks.release = PinnedOwner::release;
        callbacks.allocate = PinnedOwner::allocate; callbacks.free = PinnedOwner::free;
        ok(cugeo_raster_memory_resource_create_callbacks_v1(&config, &callbacks, &resources[side], &error),
           error, "create scalar pinned scratch provider");
      }
    }
    Jpeg2000TestPool pool(options.context, resources[0], resources[1]);
    options.pool = pool.handle;
    options.device_scratch_kind = shape & 1U ? CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY : CUGEO_RASTER_JPEG2000_SCRATCH_UNKNOWN;
    options.pinned_scratch_kind = shape & 2U ? CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY : CUGEO_RASTER_JPEG2000_SCRATCH_UNKNOWN;
    options.device_scratch_capacity_bytes = shape & 1U ? caps[0] : 0;
    options.pinned_scratch_capacity_bytes = shape & 2U ? caps[1] : 0;
    cugeo_raster_jpeg2000_prepare_receipt_v1 receipt{};
    receipt.abi_size = sizeof(receipt);
    cugeo_raster_jpeg2000_prepared *owner = nullptr;
    auto bad = options;
    bad.device_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY;
    bad.device_scratch_capacity_bytes = caps[0] + 1;
    const auto mismatch = cugeo_raster_jpeg2000_prepare_device_v1(
        source, &bad, resources[0], resources[1], &owner, &receipt, &error);
    if (mismatch != CUGEO_RASTER_INVALID_ARGUMENT || owner != nullptr)
      fail("immutable resource policy", "conflicting explicit cap was accepted");
    receipt = {}; receipt.abi_size = sizeof(receipt);
    ok(cugeo_raster_jpeg2000_prepare_device_v1(
        source, &options, resources[0], resources[1], &owner, &receipt, &error), error,
        "prepare supplied resource pair");
    if (receipt.requested_device_scratch_kind != options.device_scratch_kind ||
        receipt.requested_pinned_scratch_kind != options.pinned_scratch_kind)
      fail("scratch requested policy", "effective providers overwrote Unknown policy");
    const auto child = fork();
    if (child < 0) fail("fork PID guard", "fork failed");
    if (child == 0) {
      const auto status = cugeo_raster_jpeg2000_prepared_close_v1(&owner, &error);
      _exit(status == CUGEO_RASTER_INVALID_ARGUMENT && owner != nullptr ? 0 : 1);
    }
    int child_status = 0;
    if (waitpid(child, &child_status, 0) != child || !WIFEXITED(child_status) || WEXITSTATUS(child_status) != 0)
      fail("public native PID", "inherited close reached CUDA or consumed its owner");
    for (auto *resource : resources) cugeo_raster_memory_resource_release(resource);
    if (pinned.references == 0) fail("retained pinned owner", "provider dropped before decode");
    const auto execution_receipt = decode_and_check(owner, stream, 0, width, height, count,
        CUGEO_RASTER_UINT8, 1, oracle,
        "supplied-resources", false, 0, 0, 0, !failure, failure);
    if (!failure && (execution_receipt.device_scratch_capacity_bytes != caps[0] ||
                     execution_receipt.pinned_scratch_capacity_bytes != caps[1]))
      fail("effective resource capacity", "execution lost finite provider facts");
    if (failure) {
      decode_and_check(owner, stream, 0, width, height, count, CUGEO_RASTER_UINT8, 1,
          oracle, "supplied-resource-retry",
          false, 0, 0, 0, false, true);
      ok(cugeo_raster_jpeg2000_prepared_close_v1(&owner, &error), error, "close resource refusal");
    }
    pool.close();
    if (pinned.references != 0) fail("pinned owner cleanup", "provider retained after final decode close");
  }
  std::puts("PASS public supplied resources: four policy shapes, typed capacity/retry, effective facts and retained owners");
}

}  // namespace

int main(int argc, char **argv) {
  const bool sentinel = argc == 4 && std::string(argv[1]) == "--sentinel";
  const bool components = (argc == 8 || argc == 9) && std::string(argv[1]) == "--components";
  const bool unsupported = components && argc == 9 && std::string(argv[8]) == "--unsupported";
  const bool close_only = argc == 2 && std::string(argv[1]) == "--close-consumption";
  if (argc != 1 && !sentinel && !components && !close_only)
    fail("arguments", "expected no arguments, --close-consumption, --sentinel SOURCE ORACLE_DIR or --components SOURCE ORACLE WIDTH HEIGHT COUNT PRECISION [--unsupported]");
  const char *source_path =
      sentinel || components ? argv[2] : "tests/data/jpeg2000/raw_u8_c4_tiled.j2k";
  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "create non-default stream");
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
    fail("current context", "CUDA context is unavailable");

  cugeo_raster_jpeg2000_source *source = nullptr;
  auto error = fresh_error();
  ok(cugeo_raster_jpeg2000_source_open_v1(source_path, &source, &error), error,
     "open JPEG2000 source");
  const uint64_t expected_width = components ? std::stoull(argv[4]) : sentinel ? 10980 : 130;
  const uint64_t expected_height = components ? std::stoull(argv[5]) : sentinel ? 10980 : 98;
  const uint32_t expected_components = components ? std::stoul(argv[6]) : sentinel ? 1 : 4;
  const uint32_t expected_precision = components ? std::stoul(argv[7]) : sentinel ? 15 : 8;
  cugeo_raster_jpeg2000_info_v1 info{}; info.abi_size = sizeof(info);
  ok(cugeo_raster_jpeg2000_source_info_v1(source, &info, &error), error, "inspect source");
  if (info.width != expected_width || info.height != expected_height ||
      info.components != expected_components || info.precision != expected_precision)
    fail("source metadata", "component metadata differs");
  std::ifstream input(source_path, std::ios::binary | std::ios::ate);
  const uint64_t source_bytes = static_cast<uint64_t>(input.tellg());
  cugeo_raster_jpeg2000_prepare_options_v1 options{};
  options.abi_size = sizeof(options);
  options.backend_policy = CUGEO_RASTER_JPEG2000_BACKEND_DIRECT_NVJPEG2000;
  options.device_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_UNKNOWN;
  options.pinned_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_UNKNOWN;
  options.context = reinterpret_cast<uintptr_t>(context);
  options.stream = reinterpret_cast<uintptr_t>(stream);
  options.max_compressed_bytes = source_bytes;
  if (close_only) {
    consuming_close(source, options, stream);
    ok(cugeo_raster_jpeg2000_source_close_v1(&source, &error), error, "close consumption source");
    cuda_ok(cudaStreamDestroy(stream), "close consumption stream");
    return 0;
  }
  cugeo_raster_jpeg2000_prepare_receipt_v1 prepare_receipt{};
  prepare_receipt.abi_size = sizeof(prepare_receipt);
  cugeo_raster_jpeg2000_prepared *prepared = nullptr;
  error = fresh_error();
  const auto prepare_status = cugeo_raster_jpeg2000_prepare_device_v1(
         source, &options, nullptr, nullptr, &prepared, &prepare_receipt, &error);
  if (unsupported) {
    if (prepare_status != CUGEO_RASTER_UNSUPPORTED || prepared != nullptr ||
        prepare_receipt.first_rejection != CUGEO_RASTER_JPEG2000_REJECTION_BACKEND_REJECTED)
      fail("selected old SDK", "valid source must be typed unsupported");
    ok(cugeo_raster_jpeg2000_source_close_v1(&source, &error), error, "close unsupported source");
    cuda_ok(cudaStreamDestroy(stream), "destroy unsupported stream");
    std::puts("PASS selected SDK unsupported; metadata inspectable");
    return 0;
  }
  ok(prepare_status, error, "prepare direct JPEG2000");
  const uint32_t expected_metadata =
      sentinel ? CUGEO_RASTER_JPEG2000_METADATA_GMLJP2
               : CUGEO_RASTER_JPEG2000_METADATA_NONE;
  if (!prepared || prepare_receipt.retained_compressed_bytes != source_bytes ||
      prepare_receipt.storage_read_bytes != source_bytes ||
      prepare_receipt.compressed_host_allocation_calls != 1 ||
      prepare_receipt.backend_policy !=
          CUGEO_RASTER_JPEG2000_BACKEND_DIRECT_NVJPEG2000 ||
      prepare_receipt.fallback != 0 || prepare_receipt.resolution_levels != (components ? 2 : 5) ||
      prepare_receipt.source_width != expected_width ||
      prepare_receipt.source_height != expected_height ||
      prepare_receipt.source_components != expected_components ||
      prepare_receipt.source_precision != expected_precision ||
      prepare_receipt.metadata_authority != expected_metadata)
    fail("prepare receipt", "snapshot/direct contract drifted");
  std::printf(
      "{\"record\":\"prepare\",\"source_bytes\":%llu,"
      "\"width\":%llu,\"height\":%llu,\"components\":%u,"
      "\"precision\":%u,\"resolution_levels\":%u,"
      "\"metadata_authority\":%u,"
      "\"preparation_duration_ns\":%llu,\"fallback\":false,"
      "\"compressed_snapshot_residency\":\"host\"}\n",
      static_cast<unsigned long long>(source_bytes),
      static_cast<unsigned long long>(prepare_receipt.source_width),
      static_cast<unsigned long long>(prepare_receipt.source_height),
      prepare_receipt.source_components, prepare_receipt.source_precision,
      prepare_receipt.resolution_levels, prepare_receipt.metadata_authority,
      static_cast<unsigned long long>(prepare_receipt.preparation_duration_ns));
  if (!sentinel) {
    if (!components) consuming_close(source, options, stream);
    resource_scalar(source, options, stream, expected_width, expected_height, expected_components,
        components ? argv[3] : "tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip");
    for (bool pinned : {false, true}) {
      auto bounded = options;
      if (pinned) { bounded.pinned_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY; bounded.pinned_scratch_capacity_bytes = 1; }
      else { bounded.device_scratch_kind = CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY; bounded.device_scratch_capacity_bytes = 1; }
      cugeo_raster_jpeg2000_prepare_receipt_v1 receipt{}; receipt.abi_size = sizeof(receipt);
      cugeo_raster_jpeg2000_prepared *limited = nullptr;
      if (cugeo_raster_jpeg2000_prepare_device_v1(source, &bounded, nullptr, nullptr, &limited, &receipt, &error) != CUGEO_RASTER_INVALID_ARGUMENT || limited)
        fail("default immutable policy", "conflicting scalar scratch cap was accepted");
    }
    std::puts("PASS conflicting default scalar scratch caps: invalid 1/null");
  }
  error = fresh_error();
  ok(cugeo_raster_jpeg2000_source_close_v1(&source, &error), error,
     "close source before decode");

  if (!components) reject_reduced_resolution_roi_without_draining(
      prepared, stream, expected_components,
      sentinel ? CUGEO_RASTER_UINT16 : CUGEO_RASTER_UINT8, sentinel ? 2 : 1);

  if (components) {
    for (bool tight : {true, false})
      decode_and_check(prepared, stream, 0, expected_width, expected_height, expected_components,
          CUGEO_RASTER_UINT8, 1, argv[3], tight ? "tight" : "padded", false, 0, 0, 0, false, false, tight);
    decode_and_check(prepared, stream, 0, 13, 11, expected_components, CUGEO_RASTER_UINT8, 1,
        argv[3], "component-roi", true, 3, 4, expected_width);
    if (expected_width > 128) {
      std::string reduced = argv[3];
      reduced.replace(reduced.find(".oracle.bip"), 11, ".reduced.bip");
      decode_and_check(prepared, stream, 1, (expected_width + 1) / 2, (expected_height + 1) / 2,
          expected_components, CUGEO_RASTER_UINT8, 1, reduced.c_str(), "component-reduced");
    }
    decode_and_check(prepared, stream, 0, expected_width, expected_height, expected_components,
        CUGEO_RASTER_UINT8, 1, argv[3], "retained-close", false, 0, 0, 0, true);
    prepared = nullptr;
  } else if (sentinel) {
    const size_t dimensions[][2] = {
        {10980, 10980}, {5490, 5490}, {2745, 2745}, {1373, 1373}, {687, 687}};
    for (uint32_t discard = 0; discard < 5; ++discard) {
      const std::string oracle = std::string(argv[3]) + "/b02-discard-" +
                                 std::to_string(discard) + ".u16le";
      decode_and_check(prepared, stream, discard, dimensions[discard][0],
                       dimensions[discard][1], 1, CUGEO_RASTER_UINT16, 2,
                       oracle.c_str(), "first");
      decode_and_check(prepared, stream, discard, dimensions[discard][0],
                       dimensions[discard][1], 1, CUGEO_RASTER_UINT16, 2,
                       oracle.c_str(), "warm");
    }
    const std::string native_oracle = std::string(argv[3]) + "/b02-discard-0.u16le";
    decode_and_check(prepared, stream, 0, 513, 377, 1, CUGEO_RASTER_UINT16, 2,
                     native_oracle.c_str(), "roi-first", true, 137, 211,
                     10980);
    decode_and_check(prepared, stream, 0, 513, 377, 1, CUGEO_RASTER_UINT16, 2,
                     native_oracle.c_str(), "roi-warm", true, 137, 211,
                     10980);
  } else {
    reject_mismatched_destination(prepared, stream);
    decode_and_check(prepared, stream, 0, 130, 98, 4, CUGEO_RASTER_UINT8, 1,
                     "tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip", "first");
    decode_and_check(
        prepared, stream, 1, 65, 49, 4, CUGEO_RASTER_UINT8, 1,
        "tests/data/jpeg2000/raw_u8_c4_tiled.resolution_discard1.oracle.bip",
        "warm");
    decode_and_check(prepared, stream, 0, 33, 27, 4, CUGEO_RASTER_UINT8, 1,
                     "tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip",
                     "roi", true, 17, 19, 130, true);
    prepared = nullptr;
  }

  error = fresh_error();
  ok(cugeo_raster_jpeg2000_prepared_close_v1(&prepared, &error), error,
     "close prepared JPEG2000");
  if (prepared != nullptr) fail("prepared close", "slot was not cleared");
  cuda_ok(cudaStreamDestroy(stream), "destroy stream");
  std::puts(sentinel ? "direct nvJPEG2000 Sentinel-2 B02 native/ROI/reduced runtime passed"
                     : "direct nvJPEG2000 synthetic full/ROI/reduced runtime passed");
  return 0;
}
