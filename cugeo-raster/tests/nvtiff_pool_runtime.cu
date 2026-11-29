// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact nvTIFF decoder-pool correctness, capacity, concurrency, and lifetime rail.
#include <cugeo/raster/cuda_driver.hpp>
#include <cugeo/raster/raster.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

[[noreturn]] void fail(const char *operation, const char *detail) {
  std::fprintf(stderr, "%s: %s\n", operation, detail);
  std::exit(1);
}

void cuda_ok(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

void cugeo_raster_ok(cugeo_raster_error_code status, const cugeo_raster_error &error,
                 const char *operation) {
  if (status != CUGEO_RASTER_SUCCESS) fail(operation, error.message);
}

cugeo_raster_memory_resource *resource(uint32_t residency, uintptr_t context,
                                   int device,
                                   size_t capacity, cugeo_raster_error *error) {
  cugeo_raster_memory_resource_options_v1 options{};
  options.abi_size = sizeof(options);
  options.kind = CUGEO_RASTER_MEMORY_RESOURCE_CUDA_ASYNC_POOL;
  options.residency = residency;
  options.cuda_context = context;
  options.device_ordinal = device;
  options.guaranteed_alignment_bytes = 256;
  options.hard_capacity_bytes = capacity;
  options.record_capacity = 256;
  cugeo_raster_memory_resource *result = nullptr;
  cugeo_raster_ok(cugeo_raster_memory_resource_create_cuda_async_pool_v1(
                  &options, &result, error),
              *error, "create pool memory resource");
  return result;
}

void close_resource(cugeo_raster_memory_resource **resource, cugeo_raster_error *error) {
  cugeo_raster_ok(cugeo_raster_memory_resource_close_v1(resource, error), *error,
              "close pool memory resource");
}

cugeo_raster_device_read_request_v1 request(uint64_t id, void *destination,
                                        size_t width, size_t height,
                                        size_t bytes) {
  cugeo_raster_device_read_request_v1 value{};
  value.abi_size = sizeof(value);
  value.request_id = id;
  value.source_window.abi_size = sizeof(value.source_window);
  value.source_window.width = width;
  value.source_window.height = height;
  value.destination.abi_size = sizeof(value.destination);
  value.destination.dtype = CUGEO_RASTER_UINT16;
  value.destination.data = destination;
  value.destination.extent_bytes = bytes;
  value.destination.width = width;
  value.destination.height = height;
  value.destination.bands = 3;
  value.destination.row_stride_bytes = width * 3 * sizeof(uint16_t);
  value.destination.pixel_stride_bytes = 3 * sizeof(uint16_t);
  value.destination.band_stride_bytes = sizeof(uint16_t);
  return value;
}

cugeo_raster_device_read_result_v1 result_record() {
  cugeo_raster_device_read_result_v1 value{};
  value.abi_size = sizeof(value);
  return value;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 4) fail("arguments", "usage: nvtiff_pool_runtime PATH WIDTH HEIGHT");
  const char *path = argv[1];
  const size_t width = std::strtoull(argv[2], nullptr, 10);
  const size_t height = std::strtoull(argv[3], nullptr, 10);
  const size_t values = width * height * 3;
  const size_t bytes = values * sizeof(uint16_t);
  constexpr size_t resource_capacity = 256ULL * 1024 * 1024;
  constexpr size_t pool_retained_limit = 4 * resource_capacity;

  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  int device_ordinal = -1;
  cuda_ok(cudaGetDevice(&device_ordinal), "cudaGetDevice");
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr)
    fail("cuCtxGetCurrent", "no current CUDA context");
  cudaStream_t streams[2]{};
  for (auto &stream : streams)
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags");

  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  auto dataset = cugeo::raster::dataset::open(path);

  std::vector<uint16_t> oracle(values);
  cugeo_raster_window_v1 window{};
  window.abi_size = sizeof(window);
  window.width = width;
  window.height = height;
  cugeo_raster_native_raster_v1 host{};
  host.abi_size = sizeof(host);
  host.sample_type = CUGEO_RASTER_SAMPLE_UINT16;
  host.residency = CUGEO_RASTER_RESIDENCY_HOST;
  host.data = oracle.data();
  host.extent_bytes = bytes;
  host.width = width;
  host.height = height;
  host.bands = 3;
  host.row_stride_bytes = width * 3 * sizeof(uint16_t);
  host.pixel_stride_bytes = 3 * sizeof(uint16_t);
  host.band_stride_bytes = sizeof(uint16_t);
  cugeo_raster_ok(cugeo_raster_dataset_read_host_v1(dataset.native_handle(), 0, &window,
                                             &host, &error),
              error, "native exact oracle read");

  cugeo_raster_device_read_destination_spec_v1 destination{};
  destination.abi_size = sizeof(destination);
  destination.width = width;
  destination.height = height;
  destination.bands = 3;
  destination.dtype = CUGEO_RASTER_UINT16;
  destination.residency = CUGEO_RASTER_RESIDENCY_CUDA_DEVICE;
  destination.row_stride_bytes = host.row_stride_bytes;
  destination.pixel_stride_bytes = host.pixel_stride_bytes;
  destination.band_stride_bytes = host.band_stride_bytes;
  destination.extent_bytes = bytes;
  cugeo_raster_device_read_request_spec_v1 specification{};
  specification.abi_size = sizeof(specification);
  specification.request_id = 42;
  specification.source_window = window;
  specification.destination = destination;
  auto plan = cugeo::raster::io::nvtiff::device_read_plan::create(
      dataset, &specification, 1);
  const cugeo_raster_device_read_plan_info_v1 plan_info = plan.info();
  if (plan_info.backend_policy != CUGEO_RASTER_DEVICE_READ_BACKEND_NVTIFF ||
      plan_info.planned_backend != CUGEO_RASTER_DEVICE_READ_BACKEND_NVTIFF ||
      plan_info.has_fallback != 0 || plan.explain().empty())
    fail("plan device read", "C++ facade did not force exact nvTIFF routing");

  cugeo_raster_memory_resource *device_resources[2]{};
  cugeo_raster_memory_resource *pinned_resources[2]{};
  cugeo_raster_device_read_pool_member_v1 members[2]{};
  for (size_t index = 0; index < 2; ++index) {
    device_resources[index] = resource(
        CUGEO_RASTER_RESIDENCY_CUDA_DEVICE, reinterpret_cast<uintptr_t>(context),
        device_ordinal, resource_capacity, &error);
    pinned_resources[index] = resource(
        CUGEO_RASTER_RESIDENCY_PINNED_HOST, reinterpret_cast<uintptr_t>(context),
        device_ordinal, resource_capacity, &error);
    members[index].abi_size = sizeof(members[index]);
    members[index].stream = reinterpret_cast<uintptr_t>(streams[index]);
    members[index].device_resource = device_resources[index];
    members[index].pinned_resource = pinned_resources[index];
  }
  cugeo_raster_memory_admission_options_v1 admission_options{};
  admission_options.abi_size = sizeof(admission_options);
  admission_options.capacity_bytes = pool_retained_limit + 2 * bytes;
  admission_options.record_capacity = 2;
  cugeo_raster_memory_admission *admission = nullptr;
  cugeo_raster_ok(cugeo_raster_memory_admission_create_v1(
                  &admission_options, &admission, &error),
              error, "create pool admission");

  cugeo_raster_device_read_pool_options_v1 pool_options{};
  pool_options.abi_size = sizeof(pool_options);
  pool_options.selection_policy =
      CUGEO_RASTER_DEVICE_READ_POOL_EXPLICIT_ROUND_ROBIN;
  pool_options.members = members;
  pool_options.member_count = 2;
  pool_options.admission = admission;
  cugeo_raster_device_read_pool_info_v1 pool_info{};
  pool_info.abi_size = sizeof(pool_info);
  cugeo::raster::io::nvtiff::device_read_pool pool;

  // The summed resource hard capacities are checked before any decoder is
  // created. A one-byte-short limit must fail without a partial pool or a
  // retained allocation in any member resource.
  pool_options.retained_capacity_limit_bytes = pool_retained_limit - 1;
  cugeo_raster_device_read_pool *rejected_pool = nullptr;
  if (cugeo_raster_device_read_plan_prepare_pool_v1(
          plan.native_handle(), &pool_options, &rejected_pool, &pool_info,
          &error) !=
          CUGEO_RASTER_RESOURCE_LIMIT ||
      rejected_pool != nullptr)
    fail("prepare undersized decoder pool",
         "retained-capacity preflight did not reject atomically");
  for (size_t index = 0; index < 2; ++index) {
    cugeo_raster_memory_resource_info_v1 device_info{};
    device_info.abi_size = sizeof(device_info);
    cugeo_raster_memory_resource_info_v1 pinned_info{};
    pinned_info.abi_size = sizeof(pinned_info);
    cugeo_raster_ok(cugeo_raster_memory_resource_get_info_v1(
                    device_resources[index], &device_info, &error),
                error, "query rejected device resource");
    cugeo_raster_ok(cugeo_raster_memory_resource_get_info_v1(
                    pinned_resources[index], &pinned_info, &error),
                error, "query rejected pinned resource");
    if (device_info.current_bytes != 0 || pinned_info.current_bytes != 0 ||
        device_info.live_allocation_count != 0 ||
        pinned_info.live_allocation_count != 0)
      fail("prepare undersized decoder pool",
           "capacity rejection left retained allocations");
  }

  pool_options.retained_capacity_limit_bytes = pool_retained_limit;
  uint16_t *outputs[3]{};
  for (auto &output : outputs)
    cuda_ok(cudaMalloc(&output, bytes), "cudaMalloc output");

  // Five fresh prepared-pool owners establish the cold owner boundary. The
  // caller output allocations, native dataset open, and immutable plan are
  // deliberately outside this boundary; pool preparation, both enqueues, and
  // both waits are included. Validation D2H copies are excluded.
  constexpr size_t cold_owner_samples = 5;
  std::vector<uint64_t> cold_owner_pair_ns;
  cold_owner_pair_ns.reserve(cold_owner_samples);
  for (size_t sample = 0; sample < cold_owner_samples; ++sample) {
    cugeo_raster_device_read_result_v1 cold_results[2] = {result_record(),
                                                       result_record()};
    const auto first_request = request(42, outputs[0], width, height, bytes);
    const auto second_request = request(42, outputs[1], width, height, bytes);
    const auto started = std::chrono::steady_clock::now();
    auto cold_pool = plan.prepare_pool(pool_options);
    auto first = cold_pool.enqueue(&first_request, 1, &cold_results[0], 1);
    auto second = cold_pool.enqueue(&second_request, 1, &cold_results[1], 1);
    (void)first.wait(&cold_results[0], 1);
    (void)second.wait(&cold_results[1], 1);
    const auto finished = std::chrono::steady_clock::now();
    if (cold_results[0].status != CUGEO_RASTER_DEVICE_READ_COMPLETED ||
        cold_results[1].status != CUGEO_RASTER_DEVICE_READ_COMPLETED)
      fail("cold owner pair", "completion receipt is incomplete");
    for (size_t index = 0; index < 2; ++index) {
      std::vector<uint16_t> checked(values);
      cuda_ok(cudaMemcpy(checked.data(), outputs[index], bytes,
                         cudaMemcpyDeviceToHost),
              "copy cold exact pool output");
      if (std::memcmp(checked.data(), oracle.data(), bytes) != 0)
        fail("cold exact pool output", "pixel mismatch against oracle");
    }
    first.close();
    second.close();
    cold_pool.close();
    cold_owner_pair_ns.push_back(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started)
            .count()));
  }

  pool = plan.prepare_pool(pool_options);
  pool.configure_default();
  pool_info = pool.prepare_info();
  if (pool_info.decoder_count != 2 || pool_info.default_selection != 0 ||
      pool_info.retained_capacity_bytes != pool_retained_limit ||
      pool_info.retained_capacity_accounting_is_exact != 1 ||
      pool_info.prepared_retained_accounting_is_exact != 1 ||
      pool.explain().empty())
    fail("prepare decoder pool", "incorrect typed pool facts");

  cugeo::raster::io::nvtiff::device_read_execution executions[3];
  cugeo_raster_device_read_pool_receipt_v1 selections[3]{};
  cugeo_raster_device_read_receipt_v1 receipts[3]{};
  cugeo_raster_device_read_result_v1 results[3]{};
  for (size_t index = 0; index < 3; ++index) {
    selections[index].abi_size = sizeof(selections[index]);
    receipts[index].abi_size = sizeof(receipts[index]);
    results[index] = result_record();
  }

  // A failure after pool-slot acquisition but before backend enqueue must not
  // leak that slot. Fill the shared admission gate independently, force an
  // enqueue rejection, release the blocker, and require both members again.
  cugeo_raster_memory_lease *admission_blocker = nullptr;
  uint32_t admission_status = 0;
  cugeo_raster_ok(cugeo_raster_memory_admission_try_v1(
                  admission, pool_retained_limit + 2 * bytes, 256,
                  &admission_status, &admission_blocker, &error),
              error, "occupy pool admission gate");
  if (admission_status != CUGEO_RASTER_MEMORY_ADMISSION_ACQUIRED ||
      admission_blocker == nullptr)
    fail("occupy pool admission gate", "admission was not acquired");
  const auto admission_failed_request =
      request(42, outputs[0], width, height, bytes);
  bool admission_blocked = false;
  try {
    auto unexpected = pool.enqueue(&admission_failed_request, 1, &results[0], 1);
    (void)unexpected;
  } catch (const cugeo::raster::error &caught) {
    admission_blocked = caught.code() == cugeo::raster::error_code::would_block;
  }
  if (!admission_blocked || results[0].status != CUGEO_RASTER_DEVICE_READ_WOULD_BLOCK)
    fail("pool enqueue admission failure", "failure was not normalized");
  cugeo_raster_memory_lease_release(admission_blocker);
  admission_blocker = nullptr;
  pool_info = pool.info();
  if (pool_info.available_decoders != 2 || pool_info.live_executions != 0)
    fail("pool enqueue admission failure", "failed enqueue leaked a pool slot");
  results[0] = result_record();
  for (size_t index = 0; index < 2; ++index) {
    const auto submitted = request(42, outputs[index], width, height, bytes);
    executions[index] = pool.enqueue(&submitted, 1, &results[index], 1);
    receipts[index] = executions[index].submission_receipt();
    selections[index] = executions[index].pool_receipt();
  }
  if (selections[0].decoder_index == selections[1].decoder_index ||
      selections[0].stream == selections[1].stream)
    fail("concurrent pool enqueue", "did not select distinct members");
  const auto blocked_request = request(42, outputs[2], width, height, bytes);
  bool blocked = false;
  try {
    executions[2] = pool.enqueue(&blocked_request, 1, &results[2], 1);
  } catch (const cugeo::raster::error &caught) {
    blocked = caught.code() == cugeo::raster::error_code::would_block;
  }
  if (!blocked || results[2].status != CUGEO_RASTER_DEVICE_READ_WOULD_BLOCK ||
      executions[2].native_handle() != nullptr)
    fail("pool backpressure", "third concurrent enqueue did not would-block");

  pool_info = pool.info();
  if (pool_info.live_executions != 2 || pool_info.available_decoders != 0 ||
      pool_info.live_executions_high_water != 2 ||
      pool_info.would_block_submissions != 1 ||
      pool_info.admission_current_bytes != pool_retained_limit + 2 * bytes ||
      pool_info.admission_peak_bytes != pool_retained_limit + 2 * bytes)
    fail("query busy pool", "incorrect backpressure counters");

  for (size_t index = 0; index < 2; ++index) {
    (void)executions[index].query();
    receipts[index] = executions[index].wait(&results[index], 1);
    std::vector<uint16_t> actual(values);
    cuda_ok(cudaMemcpy(actual.data(), outputs[index], bytes,
                       cudaMemcpyDeviceToHost),
            "copy exact pool output");
    if (std::memcmp(actual.data(), oracle.data(), bytes) != 0)
      fail("exact pool output", "pixel mismatch against native TIFF oracle");
    if (index == 0)
      executions[index].close();
  }
  const auto reused_device_snapshot = receipts[1].device_resource;
  const auto reused_pinned_snapshot = receipts[1].pinned_resource;
  pool_info = pool.info();
  if (pool_info.live_executions != 0 || pool_info.available_decoders != 2 ||
      pool_info.admission_current_bytes != 0)
    fail("query released pool", "completion did not release both bounds");

  // Measure a stable explicit two-owner schedule. Validation copies remain
  // outside the timed boundary. Every recorded pair is exact and every busy
  // probe is repeated so backpressure is not a one-off observation.
  constexpr size_t warmups = 5;
  constexpr size_t recorded_samples = 30;
  std::vector<uint64_t> pair_wall_ns;
  pair_wall_ns.reserve(recorded_samples);
  uint64_t expected_first_decoder = UINT64_MAX;
  uint64_t expected_second_decoder = UINT64_MAX;
  uint64_t expected_first_stream = 0;
  uint64_t expected_second_stream = 0;
  uint64_t device_requested_high_water_bytes = 0;
  uint64_t pinned_requested_high_water_bytes = 0;
  for (size_t sample = 0; sample < warmups + recorded_samples; ++sample) {
    cugeo_raster_device_read_result_v1 pair_results[2] = {result_record(),
                                                       result_record()};
    const auto first_request = request(42, outputs[0], width, height, bytes);
    const auto second_request = request(42, outputs[1], width, height, bytes);
    const auto started = std::chrono::steady_clock::now();
    auto first = pool.enqueue(&first_request, 1, &pair_results[0], 1);
    auto second = pool.enqueue(&second_request, 1, &pair_results[1], 1);
    const auto first_selection = first.pool_receipt();
    const auto second_selection = second.pool_receipt();
    if (sample == 0) {
      expected_first_decoder = first_selection.decoder_index;
      expected_second_decoder = second_selection.decoder_index;
      expected_first_stream = first_selection.stream;
      expected_second_stream = second_selection.stream;
    }
    if (first_selection.decoder_index != expected_first_decoder ||
        second_selection.decoder_index != expected_second_decoder ||
        first_selection.stream != expected_first_stream ||
        second_selection.stream != expected_second_stream ||
        first_selection.decoder_index == second_selection.decoder_index ||
        first_selection.stream == second_selection.stream)
      fail("stable pool stream mapping", "round-robin mapping drifted");
    for (size_t attempt = 0; attempt < 2; ++attempt) {
      auto busy_result = result_record();
      bool busy = false;
      try {
        auto unexpected = pool.enqueue(&blocked_request, 1, &busy_result, 1);
        (void)unexpected;
      } catch (const cugeo::raster::error &caught) {
        busy = caught.code() == cugeo::raster::error_code::would_block;
      }
      if (!busy || busy_result.status != CUGEO_RASTER_DEVICE_READ_WOULD_BLOCK)
        fail("repeated pool backpressure", "busy probe was not deterministic");
    }
    const auto first_receipt = first.wait(&pair_results[0], 1);
    const auto second_receipt = second.wait(&pair_results[1], 1);
    const auto finished = std::chrono::steady_clock::now();
    if (pair_results[0].status != CUGEO_RASTER_DEVICE_READ_COMPLETED ||
        pair_results[1].status != CUGEO_RASTER_DEVICE_READ_COMPLETED)
      fail("timed pool pair", "completion receipt is incomplete");
    for (const auto &receipt : {first_receipt, second_receipt}) {
      if (!receipt.device_resource_known || !receipt.pinned_resource_known)
        fail("timed pool pair", "owned resource snapshot is unknown");
      device_requested_high_water_bytes =
          receipt.device_resource.peak_bytes > device_requested_high_water_bytes
              ? receipt.device_resource.peak_bytes
              : device_requested_high_water_bytes;
      pinned_requested_high_water_bytes =
          receipt.pinned_resource.peak_bytes > pinned_requested_high_water_bytes
              ? receipt.pinned_resource.peak_bytes
              : pinned_requested_high_water_bytes;
    }
    for (size_t index = 0; index < 2; ++index) {
      std::vector<uint16_t> checked(values);
      cuda_ok(cudaMemcpy(checked.data(), outputs[index], bytes,
                         cudaMemcpyDeviceToHost),
              "copy timed exact pool output");
      if (std::memcmp(checked.data(), oracle.data(), bytes) != 0)
        fail("timed exact pool output", "pixel mismatch against oracle");
    }
    if (sample >= warmups) {
      pair_wall_ns.push_back(static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started)
              .count()));
    }
    first.close();
    second.close();
  }
  pool_info = pool.info();
  if (pool_info.available_decoders != 2 || pool_info.live_executions != 0 ||
      pool_info.live_executions_high_water != 2 ||
      pool_info.admission_current_bytes != 0 ||
      pool_info.admission_peak_bytes != pool_retained_limit + 2 * bytes)
    fail("qualified pool accounting", "final pool counters are inconsistent");

  results[2] = result_record();
  receipts[2] = {};
  receipts[2].abi_size = sizeof(receipts[2]);
  selections[2] = {};
  selections[2].abi_size = sizeof(selections[2]);
  executions[2] = pool.enqueue(&blocked_request, 1, &results[2], 1);
  receipts[2] = executions[2].submission_receipt();
  selections[2] = executions[2].pool_receipt();
  pool.close();
  receipts[2] = executions[2].wait(&results[2], 1);
  std::vector<uint16_t> actual(values);
  cuda_ok(cudaMemcpy(actual.data(), outputs[2], bytes, cudaMemcpyDeviceToHost),
          "copy post-pool-close output");
  if (std::memcmp(actual.data(), oracle.data(), bytes) != 0)
    fail("pool lifetime", "pixel mismatch after pool close");
  executions[2].close();

  // Re-reading an earlier execution receipt after member reuse must return
  // the first-completion snapshot, not the resources' newer live counters.
  receipts[1] = executions[1].wait(&results[1], 1);
  if (std::memcmp(&receipts[1].device_resource, &reused_device_snapshot,
                  sizeof(reused_device_snapshot)) != 0 ||
      std::memcmp(&receipts[1].pinned_resource, &reused_pinned_snapshot,
                  sizeof(reused_pinned_snapshot)) != 0)
    fail("frozen execution receipt", "resource snapshot drifted after reuse");
  const cugeo_raster_device_read_pool_receipt_v1 retained_selection =
      executions[1].pool_receipt();
  if (retained_selection.decoder_index != selections[1].decoder_index ||
      retained_selection.stream != selections[1].stream)
    fail("retained pool selection", "selection changed after pool close");
  executions[1].close();

  // The single-decoder wrapper retains the native plan/resource/admission
  // owners. Closing the prepared wrapper after enqueue must not invalidate its
  // execution or caller destination.
  cugeo_raster_device_read_prepare_options_v1 prepare_options{};
  prepare_options.abi_size = sizeof(prepare_options);
  prepare_options.device_resource = device_resources[0];
  prepare_options.pinned_resource = pinned_resources[0];
  prepare_options.admission = admission;
  auto prepared =
      plan.prepare(cugeo::raster::stream_ref(streams[0]), prepare_options);
  if (prepared.receipt().backend != CUGEO_RASTER_DEVICE_READ_BACKEND_NVTIFF ||
      prepared.receipt().has_fallback != 0)
    fail("prepare single decoder", "incorrect typed preparation receipt");
  auto single_request = request(42, outputs[0], width, height, bytes);
  auto single_result = result_record();
  auto single_execution = prepared.enqueue(&single_request, 1, &single_result, 1);
  prepared.close();
  const auto single_receipt = single_execution.wait(&single_result, 1);
  if (single_receipt.device_complete == 0 ||
      single_result.status != CUGEO_RASTER_DEVICE_READ_COMPLETED ||
      single_execution.explain().empty())
    fail("wait single decoder", "incorrect typed completion facts");
  cuda_ok(cudaMemcpy(actual.data(), outputs[0], bytes, cudaMemcpyDeviceToHost),
          "copy single-decoder output");
  if (std::memcmp(actual.data(), oracle.data(), bytes) != 0)
    fail("single-decoder output", "pixel mismatch against native TIFF oracle");
  single_execution.close();

  cugeo::raster::io::nvtiff::trim_default_pool();
  cugeo::raster::io::nvtiff::shutdown_default_pool();

  for (size_t index = 0; index < 2; ++index) {
    close_resource(&device_resources[index], &error);
    close_resource(&pinned_resources[index], &error);
  }
  cugeo_raster_memory_admission_release(admission);
  plan.close();
  dataset.close();
  for (auto output : outputs) cuda_ok(cudaFree(output), "cudaFree output");
  for (auto stream : streams) cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  std::printf(
      "nvtiff C++ RAII decoder-pool exact runtime passed: %zu bytes, 2 streams\n",
      bytes);
  std::printf(
      "{\"schema\":\"cugeo.raster.gt5-pool-runtime-v2\","
      "\"cold_owner_samples\":%zu,\"warmups\":%zu,"
      "\"recorded_samples\":%zu,\"destination_width\":%zu,"
      "\"destination_height\":%zu,\"destination_bands\":3,"
      "\"destination_dtype\":\"uint16\","
      "\"destination_layout\":\"tight-bip\","
      "\"destination_pitch_bytes\":%zu,"
      "\"destination_addressed_bytes\":%zu,"
      "\"destination_declared_bytes\":%zu,"
      "\"logical_bytes_per_decode\":%zu,"
      "\"decoder_count\":2,\"first_decoder_index\":%llu,"
      "\"second_decoder_index\":%llu,\"first_stream\":%llu,"
      "\"second_stream\":%llu,\"retained_capacity_limit_bytes\":%llu,"
      "\"retained_capacity_bytes\":%llu,\"prepared_retained_bytes\":%llu,"
      "\"live_executions_high_water\":%llu,\"admission_peak_bytes\":%llu,"
      "\"device_requested_high_water_bytes\":%llu,"
      "\"pinned_requested_high_water_bytes\":%llu,"
      "\"submission_requests\":%llu,\"acquired_submissions\":%llu,"
      "\"would_block_submissions\":%llu,"
      "\"partial_preparation_cleanup\":\"fault-injection-unit-test\","
      "\"enqueue_failure_slot_recovered\":true,"
      "\"close_with_active_execution\":true,"
      "\"h2d_bytes\":null,\"d2h_bytes\":null,\"d2d_bytes\":null,"
      "\"compressed_storage_read_bytes\":null,"
      "\"validation_d2h_bytes_per_pair\":%zu,"
      "\"foreign_device_bytes\":null,\"foreign_pinned_bytes\":null,"
      "\"cold_owner_pair_ns\":[",
      cold_owner_samples, warmups, recorded_samples, width, height,
      width * 3 * sizeof(uint16_t), bytes, bytes, bytes,
      static_cast<unsigned long long>(expected_first_decoder),
      static_cast<unsigned long long>(expected_second_decoder),
      static_cast<unsigned long long>(expected_first_stream),
      static_cast<unsigned long long>(expected_second_stream),
      static_cast<unsigned long long>(pool_info.retained_capacity_limit_bytes),
      static_cast<unsigned long long>(pool_info.retained_capacity_bytes),
      static_cast<unsigned long long>(pool_info.prepared_retained_bytes),
      static_cast<unsigned long long>(pool_info.live_executions_high_water),
      static_cast<unsigned long long>(pool_info.admission_peak_bytes),
      static_cast<unsigned long long>(device_requested_high_water_bytes),
      static_cast<unsigned long long>(pinned_requested_high_water_bytes),
      static_cast<unsigned long long>(pool_info.submission_requests),
      static_cast<unsigned long long>(pool_info.acquired_submissions),
      static_cast<unsigned long long>(pool_info.would_block_submissions),
      2 * bytes);
  for (size_t index = 0; index < cold_owner_pair_ns.size(); ++index)
    std::printf("%s%llu", index == 0 ? "" : ",",
                static_cast<unsigned long long>(cold_owner_pair_ns[index]));
  std::printf("],\"pair_wall_ns\":[");
  for (size_t index = 0; index < pair_wall_ns.size(); ++index)
    std::printf("%s%llu", index == 0 ? "" : ",",
                static_cast<unsigned long long>(pair_wall_ns[index]));
  std::printf("]}\n");
  return 0;
}
