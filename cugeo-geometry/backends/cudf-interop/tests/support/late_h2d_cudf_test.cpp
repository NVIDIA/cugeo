// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the self-test of late_h2d_cudf.cpp, run only under
// cugeo_geometry_cuda_late_h2d_test with the shim as FORWARDER. Each exported copy
// entry in late_h2d_cudf.cpp is exercised directly: typed templates can call
// CUDA without reaching these symbols. An upload through these entries from
// pageable or pinned host memory on a non-default stream reads its source when
// the stream reaches the copy: each case holds its stream with a StreamGate
// across the call, changes the source, then opens the gate, so the device
// receives the change whatever the delay and the host's scheduling. A libcudf
// upload on the default stream reads its source at the call; libcudf's
// device-to-device and device-to-host copies deliver their bytes; each of the
// three functions the shim replaces resolves to the shim.
// Does not own: the delay itself and the proof
// (backends/cuda/tests/io/late_h2d_copies.cpp,
// backends/cuda/cmake/RunLateH2d.cmake).
#include "../check.hpp"

#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using interop_test::require;
using cugeo::geometry::cuda::test_support::StreamGate;

constexpr std::size_t kCount = 64;
constexpr char const* kEntries[] = {"memcpy_batch_async", "memcpy_async", "cuda_memcpy_async_impl"};

std::int64_t entered(int entry) {
  using Entered = std::int64_t (*)(int);
  static auto const count = cugeo::geometry::cuda::test_support::seam_symbol<Entered>(
    "cugeo_late_h2d_cudf_entered", "preload the shim of late_h2d_cudf.cpp");
  return count(entry);
}

void copy_entry(int entry, void* destination, cudf::host_span<std::int32_t> host,
                cuda::stream_ref stream) {
  void const* source = host.data();
  std::size_t const bytes = host.size_bytes();
  switch (entry) {
    case 0:
      require(cudf::detail::memcpy_batch_async(&destination, &source, &bytes, 1, stream) == cudaSuccess,
              "memcpy_batch_async");
      break;
    case 1:
      require(cudf::detail::memcpy_async(destination, source, bytes, stream) == cudaSuccess, "memcpy_async");
      break;
    case 2:
      cudf::detail::cuda_memcpy_async_impl(destination, source, bytes,
        host.is_device_accessible() ? cudf::detail::host_memory_kind::PINNED
                                    : cudf::detail::host_memory_kind::PAGEABLE, stream);
      break;
    default:
      throw std::invalid_argument("unknown copy entry");
  }
}

bool all_equal(std::vector<std::int32_t> const& values, std::int32_t expected) {
  return values.size() == kCount &&
         std::all_of(values.begin(), values.end(), [&](auto value) { return value == expected; });
}

std::vector<std::int32_t> download(rmm::device_uvector<std::int32_t> const& device, cuda::stream_ref stream) {
  return cudf::detail::make_std_vector(device, stream);
}

// Uploads `host` into preallocated device storage through `entry` while a
// gate holds the stream, sets every host element to `changed`, then opens the
// gate and returns what the device received.
std::vector<std::int32_t> upload_while_held(int entry, cudf::host_span<std::int32_t> host,
                                         std::int32_t changed) {
  rmm::cuda_stream owner;
  cuda::stream_ref const stream{owner.value()};
  rmm::device_uvector<std::int32_t> device(host.size(), stream);
  // The delay library's first call into its CUDA runtime loads that
  // runtime's modules, which can wait for every stream; an unheld upload
  // makes that call before the gate holds the stream.
  copy_entry(entry, device.data(), host, stream);
  require(cudaStreamSynchronize(stream.get()) == cudaSuccess, "the unheld upload");
  StreamGate gate(stream.get());
  require(gate.wait_entered(), "the stream reaches the gate");
  auto const before = entered(entry);
  copy_entry(entry, device.data(), host, stream);
  auto const after = entered(entry);
  std::fill(host.begin(), host.end(), changed);
  require(gate.held(), "the gate holds the stream past the change");
  gate.open();
  auto values = download(device, stream);
  require(!gate.expired(), "the gate opened before its limit");
  require(after > before, std::string(kEntries[entry]) + " reaches the shim while held");
  return values;
}

void pageable_upload_reads_in_stream_order() {
  for (int entry = 0; entry < std::ssize(kEntries); ++entry) {
    std::vector<std::int32_t> host(kCount, 1);
    require(all_equal(upload_while_held(entry, cudf::host_span<std::int32_t>{host}, 2), 2),
            std::string(kEntries[entry]) + " reads changed pageable bytes in stream order");
  }
}

void pinned_upload_reads_in_stream_order() {
  void* allocated = nullptr;
  require(cudaMallocHost(&allocated, kCount * sizeof(std::int32_t)) == cudaSuccess, "pinned allocation");
  auto* pinned = static_cast<std::int32_t*>(allocated);
  for (int entry = 0; entry < std::ssize(kEntries); ++entry) {
    std::fill(pinned, pinned + kCount, 3);
    auto const values = upload_while_held(entry, cudf::host_span<std::int32_t>{pinned, kCount, true}, 4);
    require(all_equal(values, 4), std::string(kEntries[entry]) + " reads changed pinned bytes in stream order");
  }
  require(cudaFreeHost(pinned) == cudaSuccess, "pinned release");
}

void default_stream_upload_reads_at_the_call() {
  cuda::stream_ref const stream = cudf::get_default_stream();
  require(stream.get() == cudaStreamDefault || stream.get() == cudaStreamLegacy,
          "libcudf's default stream is a default stream");
  for (int entry = 0; entry < std::ssize(kEntries); ++entry) {
    std::vector<std::int32_t> host(kCount, 5);
    rmm::device_uvector<std::int32_t> device(kCount, stream);
    auto const before = entered(entry);
    copy_entry(entry, device.data(), cudf::host_span<std::int32_t>{host}, stream);
    auto const after = entered(entry);
    std::fill(host.begin(), host.end(), 6);
    require(all_equal(download(device, stream), 5),
            std::string(kEntries[entry]) + " reads default-stream pageable bytes at the call");
    require(after > before, std::string(kEntries[entry]) + " reaches the shim on the default stream");
  }
}

// Each of the three functions, called by symbol as libcudf calls them,
// reaches the shim's definition once and delivers its bytes.
void each_symbol_resolves_to_the_shim() {
  rmm::cuda_stream owner;
  cuda::stream_ref const stream{owner.value()};
  rmm::device_uvector<std::int32_t> device(kCount, stream);
  std::vector<std::int32_t> host;
  for (int entry = 0; entry < std::ssize(kEntries); ++entry) {
    auto const* name = kEntries[entry];
    host.assign(kCount, 10 + entry);
    auto const before = entered(entry);
    copy_entry(entry, device.data(), cudf::host_span<std::int32_t>{host}, stream);
    require(entered(entry) == before + 1, std::string(name) + " resolves to the shim");
    require(all_equal(download(device, stream), 10 + entry), std::string(name) + " delivers its bytes");
  }
}

// Device-to-device and device-to-host copies through libcudf, with no host
// source: the shim forwards them and nothing is delayed.
void device_copies_only() {
  rmm::cuda_stream owner;
  cuda::stream_ref const stream{owner.value()};
  rmm::device_uvector<std::int32_t> source(kCount, stream);
  require(cudaMemsetAsync(source.data(), 0, kCount * sizeof(std::int32_t), stream.get()) == cudaSuccess,
          "fill");
  auto const copy = cudf::detail::make_device_uvector_async(
    cudf::device_span<std::int32_t const>{source}, stream, cudf::get_current_device_resource_ref());
  require(all_equal(download(copy, stream), 0), "a libcudf device copy delivers its bytes");
}
}  // namespace

// No argument runs the cases that forward host sources; --device-only runs
// device_copies_only, the run cugeo_geometry_cudf_interop_late_h2d_cudf_unforwarded expects
// the runner to refuse.
int main(int argc, char** argv) {
  if (argc == 2 && std::string_view{argv[1]} == "--device-only") {
    const std::pair<const char*, std::function<void()>> cases[] = {
        {"device_copies_only", device_copies_only}};
    return interop_test::run_cases(cases);
  }
  if (argc != 1) return 2;
  const std::pair<const char*, std::function<void()>> cases[] = {
      {"pageable_upload_reads_in_stream_order", pageable_upload_reads_in_stream_order},
      {"pinned_upload_reads_in_stream_order", pinned_upload_reads_in_stream_order},
      {"default_stream_upload_reads_at_the_call", default_stream_upload_reads_at_the_call},
      {"each_symbol_resolves_to_the_shim", each_symbol_resolves_to_the_shim},
  };
  return interop_test::run_cases(cases);
}
