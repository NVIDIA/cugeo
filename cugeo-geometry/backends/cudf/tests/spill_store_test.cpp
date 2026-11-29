// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "spill_store.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>

#include <malloc.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Refuses the spill store's 64 MiB file staging allocations while set; every
// other aligned_alloc in the process is served.
std::atomic<bool> refuse_spill_staging{false};
std::atomic<int> refused_spill_staging{0};
constexpr std::size_t kSpillStageBytes = std::size_t{64} << 20U;

}

// Interposes the C library's aligned_alloc for this executable, which links
// the spill store's objects.
extern "C" void* aligned_alloc(std::size_t alignment, std::size_t bytes) noexcept
{
  if (bytes == kSpillStageBytes && refuse_spill_staging.load()) {
    ++refused_spill_staging;
    return nullptr;
  }
  void* pointer = nullptr;
  return ::posix_memalign(&pointer, std::max(alignment, sizeof(void*)), bytes) == 0
             ? pointer
             : nullptr;
}

using cugeo::geometry::cudf::detail::SpillFileMode;
using cugeo::geometry::cudf::detail::SpillFileOpen;
using cugeo::geometry::cudf::detail::SpillStore;
using cugeo::geometry::cudf::detail::SpillStoreOptions;
using cugeo::geometry::cuda::test_support::StreamGate;

namespace {

void runtime(cudaError_t status) { assert(status == cudaSuccess); }

std::uint64_t no_host_headroom() noexcept { return 0; }
std::uint64_t one_kib_host_headroom() noexcept { return 1024; }
std::uint64_t unlimited_host_headroom() noexcept { return UINT64_MAX; }

char const* mode_name(SpillFileMode mode)
{
  switch (mode) {
    case SpillFileMode::kDirect: return "direct";
    case SpillFileMode::kBuffered: return "buffered (O_TMPFILE)";
    case SpillFileMode::kNamed: return "buffered (named, unlinked)";
  }
  return "unknown";
}

// The store opened its file the way `open` asks: kBuffered never direct
// (named where the filesystem lacks O_TMPFILE), kNamed named.
void expect_mode(SpillStore const& store, SpillFileOpen open)
{
  auto const mode = store.file_mode();
  if (open == SpillFileOpen::kBuffered) assert(mode != SpillFileMode::kDirect);
  if (open == SpillFileOpen::kNamed) assert(mode == SpillFileMode::kNamed);
}

// Both spill tiers round-trip unaligned byte ranges: host-memory appends,
// file appends spanning several staging buffers, and a mix.
void spill_store_round_trips_both_tiers(SpillFileOpen open)
{
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource cuda_resource;
  auto const stream = ::cuda::stream_ref{owned_stream};
  auto const resource = rmm::device_async_resource_ref{cuda_resource};
  std::mt19937_64 random{0x5911};
  std::vector<std::size_t> const sizes{1, 4095, 4097, 1000, 0,
                                       (64U << 20U) + 12'345, 3, 777};
  for (auto const headroom :
       {&no_host_headroom, &one_kib_host_headroom}) {
    SpillStore store{SpillStoreOptions{.host_headroom = headroom, .file_open = open}};
    expect_mode(store, open);
    std::vector<std::vector<std::uint8_t>> expected;
    std::vector<std::uint64_t> offsets;
    for (auto const size : sizes) {
      std::vector<std::uint8_t> bytes(size);
      for (auto& byte : bytes) byte = static_cast<std::uint8_t>(random());
      rmm::device_buffer device{size, stream, resource};
      if (size != 0) {
        runtime(cudaMemcpyAsync(device.data(), bytes.data(), size,
                                cudaMemcpyHostToDevice, stream.get()));
      }
      offsets.push_back(store.append(device.data(), size, stream));
      expected.push_back(std::move(bytes));
    }
    std::uint64_t total{};
    for (auto const size : sizes) total += size;
    assert(store.bytes() == total);
    assert(store.host_bytes() ==
           (headroom == &no_host_headroom ? 0u : 1 + 1000 + 3 + 777));
    // Read every append whole, then unaligned middles, in reverse order.
    for (auto const whole : {true, false}) {
      std::vector<rmm::device_buffer> outputs;
      std::vector<SpillStore::Segment> segments;
      std::vector<std::pair<std::size_t, std::size_t>> ranges;
      for (std::size_t index = sizes.size(); index-- > 0;) {
        auto const size = sizes[index];
        auto const first = whole || size < 3 ? 0 : size / 3;
        auto const count = whole || size < 3 ? size : size - first - 1;
        outputs.emplace_back(count, stream, resource);
        segments.push_back({offsets[index] + first, count,
                            outputs.back().data()});
        ranges.push_back({first, count});
      }
      store.read(segments, stream);
      for (std::size_t slot = 0; slot < segments.size(); ++slot) {
        auto const index = sizes.size() - 1 - slot;
        std::vector<std::uint8_t> actual(ranges[slot].second);
        if (!actual.empty()) {
          runtime(cudaMemcpy(actual.data(), outputs[slot].data(),
                             actual.size(), cudaMemcpyDeviceToHost));
        }
        auto const wanted = expected[index].begin() +
                            static_cast<std::ptrdiff_t>(ranges[slot].first);
        auto const mismatch = std::mismatch(actual.begin(), actual.end(), wanted);
        if (mismatch.first != actual.end()) {
          std::fprintf(stderr,
                       "spill host headroom %llu whole %d append %zu offset %zu bytes %zu: "
                       "first mismatch at %zu got %u want %u\n",
                       static_cast<unsigned long long>(headroom()), int(whole), index,
                       ranges[slot].first, ranges[slot].second,
                       static_cast<std::size_t>(mismatch.first - actual.begin()),
                       unsigned(*mismatch.first), unsigned(*mismatch.second));
        }
        assert(mismatch.first == actual.end());
      }
    }
  }
}

// The file mode a default SpillStore got in the temporary directory, with
// the directory's filesystem magic.
void print_file_mode()
{
  std::error_code error;
  auto directory = std::filesystem::temp_directory_path(error);
  if (error) directory = "/tmp";
  auto const* mode = mode_name(SpillStore{}.file_mode());
  struct statfs info{};
  auto const magic = ::statfs(directory.c_str(), &info) == 0
                         ? static_cast<unsigned long long>(info.f_type)
                         : 0ULL;
  std::printf("spill file in %s: %s I/O, filesystem magic 0x%llx, page size %ld\n",
              directory.c_str(), mode, magic, ::sysconf(_SC_PAGESIZE));
}

// Reads `ranges` (append index, first byte, bytes) in one call and compares
// them with the appended bytes.
void read_and_compare(
    SpillStore& store, std::vector<std::vector<std::uint8_t>> const& expected,
    std::vector<std::uint64_t> const& offsets,
    std::vector<std::array<std::size_t, 3>> const& ranges, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  std::vector<rmm::device_buffer> outputs;
  std::vector<SpillStore::Segment> segments;
  for (auto const& [index, first, count] : ranges) {
    outputs.emplace_back(count, stream, resource);
    segments.push_back({offsets[index] + first, count, outputs.back().data()});
  }
  store.read(segments, stream);
  for (std::size_t slot = 0; slot < ranges.size(); ++slot) {
    auto const [index, first, count] = ranges[slot];
    std::vector<std::uint8_t> actual(count);
    if (count != 0) {
      runtime(cudaMemcpy(actual.data(), outputs[slot].data(), count,
                         cudaMemcpyDeviceToHost));
    }
    auto const wanted = expected[index].begin() + static_cast<std::ptrdiff_t>(first);
    auto const mismatch = std::mismatch(actual.begin(), actual.end(), wanted);
    if (mismatch.first != actual.end()) {
      std::fprintf(stderr,
                   "spill append %zu offset %zu bytes %zu: first mismatch at %zu got %u "
                   "want %u\n",
                   index, first, count,
                   static_cast<std::size_t>(mismatch.first - actual.begin()),
                   unsigned(*mismatch.first), unsigned(*mismatch.second));
    }
    assert(mismatch.first == actual.end());
  }
}

// File reads over more staging batches than the two buffers hold, so each
// buffer is refilled while the other's copies run, with unaligned starts and
// lengths that cross the 64 MiB staging and 8 MiB part boundaries, and
// appends between reads. A nonzero `read_delay` delays every batch's file
// read, so a batch copied before its read completes copies the bytes of the
// batch two before it.
void spill_store_refills_staging_across_appends(SpillFileOpen open,
                                                std::chrono::milliseconds read_delay)
{
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource cuda_resource;
  auto const stream = ::cuda::stream_ref{owned_stream};
  auto const resource = rmm::device_async_resource_ref{cuda_resource};
  std::mt19937_64 random{0x3232};
  constexpr std::size_t kMiB = std::size_t{1} << 20U;
  SpillStore store{SpillStoreOptions{
      .host_headroom = &no_host_headroom, .file_open = open, .read_delay = read_delay}};
  expect_mode(store, open);
  std::vector<std::vector<std::uint8_t>> expected;
  std::vector<std::uint64_t> offsets;
  auto const append = [&](std::size_t size) {
    std::vector<std::uint8_t> bytes(size);
    for (auto& byte : bytes) byte = static_cast<std::uint8_t>(random());
    rmm::device_buffer device{size, stream, resource};
    if (size != 0) {
      runtime(cudaMemcpyAsync(device.data(), bytes.data(), size, cudaMemcpyHostToDevice,
                              stream.get()));
    }
    offsets.push_back(store.append(device.data(), size, stream));
    expected.push_back(std::move(bytes));
  };
  append(3 * 64 * kMiB + 777);
  append(4097);
  append(8 * kMiB + 1);
  read_and_compare(store, expected, offsets, {{0, 0, 3 * 64 * kMiB + 777}}, stream,
                   resource);
  append(5000);
  read_and_compare(store, expected, offsets,
                   {{3, 1, 4998},
                    {0, 64 * kMiB - 5, 2 * 64 * kMiB + 11},
                    {1, 0, 4097},
                    {2, 1, 8 * kMiB},
                    {0, 4095, 3 * kMiB + 2},
                    {0, 3 * 64 * kMiB, 777}},
                   stream, resource);
  append(1);
  read_and_compare(store, expected, offsets,
                   {{4, 0, 1}, {2, 8 * kMiB, 1}, {0, 0, 3 * 64 * kMiB + 777}}, stream,
                   resource);
}

// File appends far smaller than a staging buffer, of unaligned lengths,
// share staging buffers: 150 appends of about 1 MiB fill more than two, so
// appends straddle buffer boundaries at unaligned staged positions. Each
// round-trips, read in reverse order, then middles that cross the
// boundaries, then again after more appends refill a written buffer.
void spill_store_packs_small_file_appends(SpillFileOpen open)
{
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource cuda_resource;
  auto const stream = ::cuda::stream_ref{owned_stream};
  auto const resource = rmm::device_async_resource_ref{cuda_resource};
  std::mt19937_64 random{0x7a11};
  constexpr std::size_t kMiB = std::size_t{1} << 20U;
  SpillStore store{SpillStoreOptions{.host_headroom = &no_host_headroom, .file_open = open}};
  expect_mode(store, open);
  std::vector<std::vector<std::uint8_t>> expected;
  std::vector<std::uint64_t> offsets;
  auto const append = [&](std::size_t size) {
    std::vector<std::uint8_t> bytes(size);
    for (auto& byte : bytes) byte = static_cast<std::uint8_t>(random());
    rmm::device_buffer device{size, stream, resource};
    if (size != 0) {
      runtime(cudaMemcpyAsync(device.data(), bytes.data(), size, cudaMemcpyHostToDevice,
                              stream.get()));
    }
    offsets.push_back(store.append(device.data(), size, stream));
    expected.push_back(std::move(bytes));
  };
  for (std::size_t index = 0; index < 150; ++index) {
    append(kMiB - 4096 + random() % 8192);
  }
  std::vector<std::array<std::size_t, 3>> wholes;
  for (auto index = expected.size(); index-- > 0;) {
    wholes.push_back({index, 0, expected[index].size()});
  }
  read_and_compare(store, expected, offsets, wholes, stream, resource);
  std::vector<std::array<std::size_t, 3>> middles;
  for (std::size_t index = 0; index < expected.size(); index += 7) {
    middles.push_back({index, 3, expected[index].size() - 5});
  }
  read_and_compare(store, expected, offsets, middles, stream, resource);
  for (std::size_t index = 0; index < 70; ++index) append(kMiB + 1 + random() % 4096);
  append(1);
  read_and_compare(store, expected, offsets,
                   {{219, 1, expected[219].size() - 1}, {220, 0, 1}, {0, 0, expected[0].size()},
                    {149, 0, expected[149].size()}, {150, 4095, 2}},
                   stream, resource);
}

}

// A file staging buffer the host cannot allocate is host exhaustion,
// reported as CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED through the API boundary. More
// refusals than the store has staging buffers leave every slot free again:
// the next append allocates, rather than waiting for a buffer that does not
// exist.
void spill_staging_allocation_failure_is_host_exhaustion()
{
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource cuda_resource;
  auto const stream = ::cuda::stream_ref{owned_stream};
  SpillStore store{SpillStoreOptions{.host_headroom = &no_host_headroom}};
  rmm::device_buffer device{4096, stream, rmm::device_async_resource_ref{cuda_resource}};
  refuse_spill_staging = true;
  for (int attempt = 0; attempt < 17; ++attempt) {
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const status = cugeo::geometry::cudf::detail::boundary(&diagnostic, [&] {
      static_cast<void>(store.append(device.data(), 4096, stream));
    });
    if (status != CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED ||
        std::strstr(diagnostic.message, "spill file staging") == nullptr) {
      std::fprintf(stderr, "refused spill staging: status %d (%s)\n",
                   static_cast<int>(status), diagnostic.message);
    }
    assert(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED);
    assert(std::strstr(diagnostic.message, "spill file staging") != nullptr);
  }
  refuse_spill_staging = false;
  assert(refused_spill_staging.load() == 17);
  assert(store.bytes() == 0);
  assert(store.append(device.data(), 4096, stream) == 0);
  assert(store.bytes() == 4096);
}

#if !defined(__GLIBC__)
#error "the heap-return case reads glibc's main-arena heap"
#endif

// The resident bytes of the main arena's heap: the [heap] mapping's Rss in
// /proc/self/smaps.
std::uint64_t heap_resident_bytes()
{
  std::ifstream smaps{"/proc/self/smaps"};
  std::string line;
  bool heap = false;
  while (std::getline(smaps, line)) {
    if (line.ends_with("[heap]")) {
      heap = true;
    } else if (heap && line.starts_with("Rss:")) {
      return std::stoull(line.substr(4)) << 10U;
    }
  }
  return 0;
}

// Destroying a store that held host extents returns their heap memory to
// the operating system, even below a heap allocation that outlives the
// store, which keeps glibc's automatic trim of the heap top from reaching
// them. 24 extents of 16 MiB, under a mmap threshold fixed at 32 MiB, come
// from the main arena's heap.
void destroyed_store_returns_host_extents_to_the_os()
{
  constexpr std::size_t kExtent = std::size_t{16} << 20U;
  constexpr std::size_t kExtents = 24;
  constexpr std::uint64_t kSlack = std::uint64_t{64} << 20U;
  if (mallopt(M_MMAP_THRESHOLD, 32 << 20) != 1) {
    std::fprintf(stderr, "mallopt(M_MMAP_THRESHOLD) refused\n");
    std::abort();
  }
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource cuda_resource;
  auto const stream = ::cuda::stream_ref{owned_stream};
  rmm::device_buffer device{kExtent, stream, rmm::device_async_resource_ref{cuda_resource}};
  runtime(cudaMemsetAsync(device.data(), 0x5a, kExtent, stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  // Earlier cases' freed heap stays resident and the store's extents would
  // reuse it without growing the heap: release it before the baseline.
  malloc_trim(0);
  auto const before = heap_resident_bytes();
  std::uint64_t holding{};
  std::vector<std::byte> outlives_the_store;
  {
    SpillStore store{SpillStoreOptions{.host_headroom = &unlimited_host_headroom}};
    for (std::size_t extent = 0; extent < kExtents; ++extent) {
      static_cast<void>(store.append(device.data(), kExtent, stream));
    }
    assert(store.host_bytes() == kExtent * kExtents);
    outlives_the_store.assign(std::size_t{1} << 20U, std::byte{1});
    holding = heap_resident_bytes();
  }
  auto const after = heap_resident_bytes();
  std::printf("host extents: [heap] Rss %llu before, %llu with the store, %llu after\n",
              static_cast<unsigned long long>(before), static_cast<unsigned long long>(holding),
              static_cast<unsigned long long>(after));
  assert(holding >= before + kExtent * kExtents / 2);
  assert(after < before + kSlack);
}

// A read that fails on a later segment after queueing host-extent copies
// leaves nothing in flight when its exception escapes: the destroyed store
// frees the extents those copies read. A stream gate holds the stream ahead
// of the copies and a thread opens it 300 ms later, so a read that unwinds
// without a stream fence returns while the stream is still held.
void failed_read_fences_queued_host_copies()
{
  constexpr std::size_t kBytes = 4096;
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource cuda_resource;
  auto const stream = ::cuda::stream_ref{owned_stream};
  rmm::device_buffer device{kBytes, stream, rmm::device_async_resource_ref{cuda_resource}};
  runtime(cudaMemsetAsync(device.data(), 0x5a, kBytes, stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  {
    SpillStore store{SpillStoreOptions{.host_headroom = &unlimited_host_headroom}};
    auto const offset = store.append(device.data(), kBytes, stream);
    assert(store.host_bytes() == kBytes);
    rmm::device_buffer first{kBytes, stream, rmm::device_async_resource_ref{cuda_resource}};
    rmm::device_buffer second{kBytes, stream, rmm::device_async_resource_ref{cuda_resource}};
    std::array<SpillStore::Segment, 3> const segments{{
        {offset, kBytes, first.data()},
        {offset + 1, kBytes / 2, second.data()},
        {offset + kBytes, 1, second.data()},
    }};
    StreamGate gate{stream.get(), std::chrono::seconds(30)};
    assert(gate.wait_entered());
    std::thread opener{[&gate] {
      std::this_thread::sleep_for(std::chrono::milliseconds{300});
      gate.open();
    }};
    bool failed = false;
    try {
      store.read(segments, stream);
    } catch (cugeo::geometry::cudf::detail::StatusError const&) {
      failed = true;
    }
    auto const idle = cudaStreamQuery(stream.get());
    auto const held = gate.held();
    opener.join();
    runtime(cudaStreamSynchronize(stream.get()));
    if (!failed || held || gate.expired() || idle != cudaSuccess) {
      std::fprintf(stderr, "failed read: threw %d, gate held %d, expired %d, stream query %d\n",
                   int(failed), int(held), int(gate.expired()), static_cast<int>(idle));
    }
    assert(failed);
    assert(!held);
    assert(!gate.expired());
    assert(idle == cudaSuccess);
  }
}

int main()
{
  runtime(cudaSetDevice(0));
  print_file_mode();
  for (auto const open : {SpillFileOpen::kAny, SpillFileOpen::kBuffered, SpillFileOpen::kNamed}) {
    spill_store_round_trips_both_tiers(open);
    spill_store_refills_staging_across_appends(open, std::chrono::milliseconds{0});
    spill_store_packs_small_file_appends(open);
  }
  spill_store_refills_staging_across_appends(SpillFileOpen::kAny, std::chrono::milliseconds{50});
  spill_staging_allocation_failure_is_host_exhaustion();
  destroyed_store_returns_host_extents_to_the_os();
  failed_read_fences_queued_host_copies();
}
