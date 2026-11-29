// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shapefile host staging through a context's host allocator when the wait
// that retires a staging buffer fails (cudaEventSynchronize,
// cudaEventRecord and cudaStreamSynchronize are interposed here to fail on
// demand).
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/native_test_context.hpp"

#include <cuda_runtime_api.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <string_view>

namespace {

int checks = 0;

void expect(bool condition, std::string const& message) {
  if (!condition) {
    std::fprintf(stderr, "shapefile_staging_retirement_test: %s\n", message.c_str());
    std::exit(1);
  }
  ++checks;
}

std::atomic<bool> fail_event_wait{false};
std::atomic<bool> fail_event_record{false};
std::atomic<bool> fail_stream_wait_after_record{false};
std::atomic<bool> record_failed{false};
std::atomic<std::uint64_t> failed_waits{0};

using cugeo::geometry::cuda::test_support::next_symbol;

}

extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  static auto const real = next_symbol<cudaError_t (*)(cudaEvent_t)>("cudaEventSynchronize");
  auto const status = real(event);
  if (status == cudaSuccess && fail_event_wait.load()) {
    ++failed_waits;
    return cudaErrorLaunchFailure;
  }
  return status;
}

extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  static auto const real = next_symbol<cudaError_t (*)(cudaEvent_t, cudaStream_t)>("cudaEventRecord");
  if (fail_event_record.exchange(false)) {
    record_failed = true;
    return cudaErrorLaunchFailure;
  }
  return real(event, stream);
}

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  static auto const real = next_symbol<cudaError_t (*)(cudaStream_t)>("cudaStreamSynchronize");
  auto const status = real(stream);
  if (status == cudaSuccess && fail_stream_wait_after_record.load() && record_failed.load()) {
    ++failed_waits;
    return cudaErrorLaunchFailure;
  }
  return status;
}

namespace {

constexpr std::uint64_t kMiB = 1024 * 1024;
// The Shapefile stager's buffers are the only host blocks lent at 64-byte
// alignment.
constexpr std::uint64_t kStagingAlignment = 64;

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

// A context's host allocator: page-locked, mapped blocks, tracked.
struct Host final {
  std::mutex mutex;
  std::map<void*, std::pair<std::uint64_t, std::uint64_t>> blocks;
  std::atomic<std::uint64_t> staging_lent{0}, staging_returned{0};
  std::atomic<int> releases{0};

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t size, std::uint64_t alignment,
                               std::uintptr_t, void** out) {
    auto& self = *static_cast<Host*>(state);
    void* block = nullptr;
    if (cudaHostAlloc(&block, size == 0 ? 1 : size, cudaHostAllocMapped) != cudaSuccess)
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    std::lock_guard lock{self.mutex};
    self.blocks.emplace(block, std::make_pair(size, alignment));
    if (alignment == kStagingAlignment) ++self.staging_lent;
    *out = block;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t size, std::uint64_t alignment,
                         std::uintptr_t) {
    auto& self = *static_cast<Host*>(state);
    {
      std::lock_guard lock{self.mutex};
      auto const found = self.blocks.find(pointer);
      expect(found != self.blocks.end() && found->second == std::make_pair(size, alignment),
             "foreign host block");
      self.blocks.erase(found);
    }
    if (alignment == kStagingAlignment) ++self.staging_returned;
    expect(cudaFreeHost(pointer) == cudaSuccess, "host block free");
  }
  static void release(void* state) { ++static_cast<Host*>(state)->releases; }

  [[nodiscard]] std::uint64_t staging_held() {
    std::lock_guard lock{mutex};
    std::uint64_t held = 0;
    for (auto const& [block, shape] : blocks) held += shape.second == kStagingAlignment;
    return held;
  }

  cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    value.release = release;
    return value;
  }
};

cugeo_geometry_cudf_context* create_context(cugeo_geometry_cudf_allocator const& host) {
  return cugeo::geometry::cudf::test::create_native_context({.maximum_rows = 1'000'000,
                                                    .spatial_device_bytes = 256 * kMiB,
                                                    .host_allocator = &host});
}

// Reads every column of `path` (no projection) with host staging in
// `chunk`-byte chunks (0: the default, one chunk per component of the
// fixture, so only the read's final wait retires the buffers); returns the
// read's status.
cugeo_geometry_cudf_status read(cugeo_geometry_cudf_context* context, std::string const& path, std::string* message,
                  std::uint64_t chunk = 64) {
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_shapefile_source_desc);
  descriptor.path = bytes(path);
  descriptor.read_chunk_bytes = chunk;
  descriptor.staging = CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_HOST;
  cugeo_geometry_cudf_shapefile_source* source = nullptr;
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(cugeo_geometry_cudf_shapefile_source_open(context, &descriptor, &source, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
         std::string{"open: "} + diag.message);
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.input_id = bytes("shapefile");
  cugeo_geometry_cudf_table* table = nullptr;
  diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = cugeo_geometry_cudf_shapefile_source_read(source, &projection, &table, &diag);
  if (message != nullptr) *message = diag.message;
  if (table != nullptr) cugeo_geometry_cudf_table_release(table);
  cugeo_geometry_cudf_shapefile_source_release(source);
  return status;
}

}

int main(int argc, char** argv) {
  expect(argc == 2, "usage: shapefile_staging_retirement_test FIXTURE_DIR");
  auto const path = std::string{argv[1]} + "/points.shp";

  {
    auto* host = new Host{};
    auto const callbacks = host->callbacks();
    auto* context = create_context(callbacks);
    std::string message;
    auto const status = read(context, path, &message);
    expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS, "baseline read " + std::to_string(status) + " " + message);
    expect(host->staging_lent.load() >= 2 && host->staging_returned == host->staging_lent,
           "baseline staging buffers not lent and returned");
    cugeo_geometry_cudf_context_release(context);
    expect(host->releases.load() == 1 && host->blocks.empty(), "baseline release");
    delete host;
  }

  // Every completion wait fails: the read fails and keeps both buffers.
  {
    auto* host = new Host{};  // Kept: its blocks are never returned.
    auto const callbacks = host->callbacks();
    auto* context = create_context(callbacks);
    std::string message;
    fail_event_wait = true;
    auto const status = read(context, path, &message);
    fail_event_wait = false;
    expect(status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
           "a failed staging wait read " + std::to_string(status) + " " + message);
    expect(failed_waits.load() != 0, "no wait failed");
    expect(host->staging_lent.load() >= 2 && host->staging_returned.load() + 2 ==
                                                 host->staging_lent.load() &&
               host->staging_held() == 2,
           "a staging buffer returned after its wait failed: lent " +
               std::to_string(host->staging_lent.load()) + ", returned " +
               std::to_string(host->staging_returned.load()));
    cugeo_geometry_cudf_context_release(context);
    expect(host->releases.load() == 0, "release called with staging buffers kept");
    std::printf("failed wait: %s; %llu failed waits, 2 buffers kept\n", message.c_str(),
                static_cast<unsigned long long>(failed_waits.load()));
  }

  // One chunk per component: the read's final wait fails, and the read fails
  // with it instead of succeeding over buffers it could not retire.
  {
    auto* host = new Host{};  // Kept: its blocks are never returned.
    auto const callbacks = host->callbacks();
    auto* context = create_context(callbacks);
    std::string message;
    auto const waits = failed_waits.load();
    fail_event_wait = true;
    auto const status = read(context, path, &message, 0);
    fail_event_wait = false;
    expect(failed_waits.load() > waits, "no final wait failed");
    expect(status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
           "a failed final wait read " + std::to_string(status) + " " + message);
    expect(host->staging_held() >= 1, "a buffer returned after its final wait failed");
    cugeo_geometry_cudf_context_release(context);
    expect(host->releases.load() == 0, "release called with a staging buffer kept");
  }

  // An event record fails after its copy was submitted: the read fails and
  // the buffer is retired by its stream, then returned.
  {
    auto* host = new Host{};
    auto const callbacks = host->callbacks();
    auto* context = create_context(callbacks);
    std::string message;
    record_failed = false;
    fail_event_record = true;
    auto const status = read(context, path, &message);
    fail_event_record = false;
    expect(record_failed.load(), "no event record failed");
    expect(status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
           "a failed event record read " + std::to_string(status) + " " + message);
    expect(host->staging_held() == 0 && host->staging_returned == host->staging_lent,
           "a buffer retired by its stream not returned");
    cugeo_geometry_cudf_context_release(context);
    expect(host->releases.load() == 1, "release after a retired failure");
    delete host;
  }

  // The record fails and so does the stream wait that would retire it.
  {
    auto* host = new Host{};  // Kept: a block is never returned.
    auto const callbacks = host->callbacks();
    auto* context = create_context(callbacks);
    std::string message;
    auto const waits = failed_waits.load();
    record_failed = false;
    fail_stream_wait_after_record = true;
    fail_event_record = true;
    auto const status = read(context, path, &message);
    fail_event_record = false;
    fail_stream_wait_after_record = false;
    expect(record_failed.load() && failed_waits.load() > waits, "no record and wait failed");
    expect(status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
           "a failed record and wait read " + std::to_string(status) + " " + message);
    expect(host->staging_held() >= 1, "a buffer returned without a retiring wait");
    cugeo_geometry_cudf_context_release(context);
    expect(host->releases.load() == 0, "release called with a staging buffer kept");
  }
  std::printf("shapefile_staging_retirement_test: %d checks\n", checks);
  return 0;
}
