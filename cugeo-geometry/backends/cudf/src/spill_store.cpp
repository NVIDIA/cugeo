// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "spill_store.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "cuda_failure.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>

#include <fcntl.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

// Host staging buffer size, the part size one I/O thread moves at a time,
// and the staging buffers file writes may hold in flight. Parallel parts let
// buffered file I/O approach the device's bandwidth (a single stream measured
// about 1.3 GB/s on NVMe); in-flight writes let the producer run ahead of the
// disk by up to kWriteBuffers * kStageBytes of host memory.
constexpr std::uint64_t kStageBytes = 64ULL << 20U;
constexpr std::uint64_t kPartBytes = 8ULL << 20U;
constexpr unsigned kMaximumThreads = 8;
constexpr std::size_t kWriteBuffers = 16;
// Direct I/O alignment of file offsets, lengths and host buffers.
constexpr std::uint64_t kAlignment = 4096;

constexpr std::uint64_t align_down(std::uint64_t value) noexcept
{
  return value / kAlignment * kAlignment;
}

constexpr std::uint64_t align_up(std::uint64_t value) noexcept
{
  return align_down(value + kAlignment - 1);
}

double elapsed_ms(std::chrono::steady_clock::time_point started) noexcept
{
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - started)
      .count();
}

[[noreturn]] void throw_io(int error, char const* subject)
{
  throw StatusError(error == ENOSPC || error == EDQUOT
                        ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
                        : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                    subject);
}

// Spill bytes are written once and read once, so they bypass the page cache
// (O_DIRECT) where the filesystem allows: the kernel neither copies them nor
// reclaims and writes back dirty pages against the input scan's reads.
int open_anonymous(SpillFileOpen start, SpillFileMode& mode)
{
  std::error_code error;
  auto directory = std::filesystem::temp_directory_path(error);
  if (error) directory = "/tmp";
  if (start != SpillFileOpen::kNamed) {
    for (auto const direct : {O_DIRECT, 0}) {
      if (direct != 0 && start == SpillFileOpen::kBuffered) continue;
      auto const descriptor = ::open(
          directory.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC | direct, 0600);
      if (descriptor >= 0) {
        mode = direct != 0 ? SpillFileMode::kDirect : SpillFileMode::kBuffered;
        return descriptor;
      }
    }
  }
  // Filesystems without O_TMPFILE: create and unlink at once.
  auto pattern = (directory / "cugeo-geometry-cudf-spill-XXXXXX").string();
  std::vector<char> path(pattern.begin(), pattern.end());
  path.push_back('\0');
  auto const descriptor = ::mkostemp(path.data(), O_CLOEXEC);
  if (descriptor < 0) throw_io(errno, "create spill file");
  ::unlink(path.data());
  mode = SpillFileMode::kNamed;
  return descriptor;
}

struct Part final {
  std::uint64_t offset{};
  std::uint64_t bytes{};
  std::byte* host{};
};

// Moves every part with pwrite or pread on up to kMaximumThreads threads.
// Parts start at aligned file offsets and host addresses and span aligned
// lengths.
void transfer_parts(int descriptor, std::vector<Part> const& parts,
                    bool write)
{
  auto const subject = write ? "write spill file" : "read spill file";
  auto run = [&](std::size_t first, std::size_t stride) {
    for (auto index = first; index < parts.size(); index += stride) {
      auto const& part = parts[index];
      std::uint64_t done{};
      while (done < part.bytes) {
        auto const count = static_cast<std::size_t>(part.bytes - done);
        auto const offset = static_cast<off_t>(part.offset + done);
        auto const moved =
            write ? ::pwrite(descriptor, part.host + done, count, offset)
                  : ::pread(descriptor, part.host + done, count, offset);
        if (moved < 0) {
          if (errno == EINTR) continue;
          throw_io(errno, subject);
        }
        if (moved == 0) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
        done += static_cast<std::uint64_t>(moved);
      }
    }
  };
  auto const threads = static_cast<unsigned>(
      std::min<std::size_t>(kMaximumThreads, parts.size()));
  if (threads <= 1) {
    run(0, 1);
    return;
  }
  std::vector<std::future<void>> workers;
  workers.reserve(threads - 1);
  for (unsigned thread = 1; thread < threads; ++thread) {
    workers.push_back(std::async(std::launch::async, run, thread, threads));
  }
  std::exception_ptr failure;
  try {
    run(0, threads);
  } catch (...) {
    failure = std::current_exception();
  }
  for (auto& worker : workers) {
    try {
      worker.get();
    } catch (...) {
      if (!failure) failure = std::current_exception();
    }
  }
  if (failure) std::rethrow_exception(failure);
}

void split_into(std::vector<Part>& parts, std::uint64_t offset,
                std::uint64_t bytes, std::byte* host)
{
  for (std::uint64_t done = 0; done < bytes; done += kPartBytes) {
    parts.push_back(
        {offset + done, std::min(kPartBytes, bytes - done), host + done});
  }
}

// `available` less host_memory_reserve(`total`).
std::uint64_t above_reserve(std::uint64_t total, std::uint64_t available) noexcept
{
  auto const reserve = host_memory_reserve(total);
  return available > reserve ? available - reserve : 0;
}

// The first unsigned value of `file`, or nothing ("max", missing).
std::optional<std::uint64_t> read_value(std::filesystem::path const& file) noexcept
{
  auto* in = std::fopen(file.c_str(), "r");
  if (in == nullptr) return std::nullopt;
  unsigned long long value{};
  auto const read = std::fscanf(in, "%llu", &value);
  std::fclose(in);
  if (read != 1) return std::nullopt;
  return value;
}

// The page cache a cgroup's charge holds (reclaimable): its active and
// inactive file pages.
std::uint64_t cgroup_file_bytes(std::filesystem::path const& group) noexcept
{
  auto* stat = std::fopen((group / "memory.stat").c_str(), "r");
  if (stat == nullptr) return 0;
  std::uint64_t file{};
  char line[256];
  while (std::fgets(line, sizeof(line), stat) != nullptr) {
    unsigned long long bytes{};
    if (std::sscanf(line, "active_file %llu", &bytes) == 1 ||
        std::sscanf(line, "inactive_file %llu", &bytes) == 1) {
      file += bytes;
    }
  }
  std::fclose(stat);
  return file;
}

// Host memory a spill may still take: MemAvailable, and below every
// memory.max of this process's cgroup (v2) and its ancestors what that
// limit leaves over the group's charge less its page cache, each less a
// headroom of max(the total or limit / 8, 2 GiB) for everything else.
std::uint64_t host_spill_headroom() noexcept
{
  cugeo_geometry_cuda_host_memory memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_host_memory);
  if (cugeo_geometry_cuda_host_memory_get(&memory, nullptr) != CUGEO_GEOMETRY_CUDA_SUCCESS) return 0;
  auto headroom = above_reserve(memory.total_bytes, memory.available_bytes);
  auto* self = std::fopen("/proc/self/cgroup", "r");
  if (self == nullptr) return headroom;
  std::string relative;
  char line[256];
  while (std::fgets(line, sizeof(line), self) != nullptr) {
    std::string_view entry{line};
    if (entry.starts_with("0::/")) {
      entry.remove_prefix(4);
      while (!entry.empty() && (entry.back() == '\n' || entry.back() == '/')) {
        entry.remove_suffix(1);
      }
      relative = std::string{entry};
    }
  }
  std::fclose(self);
  try {
    std::filesystem::path group = std::filesystem::path{"/sys/fs/cgroup"} / relative;
    for (;;) {
      auto const limit = read_value(group / "memory.max");
      auto const charged = read_value(group / "memory.current");
      if (limit && charged) {
        auto const file = std::min(*charged, cgroup_file_bytes(group));
        auto const used = *charged - file;
        headroom =
            std::min(headroom, above_reserve(*limit, *limit > used ? *limit - used : 0));
      }
      if (relative.empty()) break;
      auto const cut = relative.find_last_of('/');
      relative = cut == std::string::npos ? std::string{} : relative.substr(0, cut);
      group = std::filesystem::path{"/sys/fs/cgroup"} / relative;
    }
  } catch (...) {
    // An unreadable hierarchy leaves MemAvailable's answer.
  }
  return headroom;
}

void synchronize(::cuda::stream_ref stream, char const* subject)
{
  require_cuda(cudaStreamSynchronize(stream.get()), subject);
}

}

std::uint64_t host_memory_reserve(std::uint64_t total) noexcept
{
  return std::max<std::uint64_t>(total / 8, 2ULL << 30U);
}

struct AlignedFree final {
  void operator()(std::byte* pointer) const noexcept { std::free(pointer); }
};
using Buffer = std::unique_ptr<std::byte, AlignedFree>;

// File writes run on one background thread, in order, from staging buffers
// the producer fills with device-to-host copies of one or more appends.
struct SpillStore::State final {
  explicit State(SpillStoreOptions const& options)
      : descriptor(open_anonymous(options.file_open, mode)),
        host_headroom(options.host_headroom != nullptr ? options.host_headroom
                                                       : host_spill_headroom),
        read_delay(options.read_delay)
  {
  }
  State(State const&) = delete;
  State& operator=(State const&) = delete;
  ~State() noexcept
  {
    {
      std::lock_guard lock{mutex};
      stopping = true;
    }
    changed.notify_all();
    if (writer.joinable()) writer.join();
    ::close(descriptor);
#if defined(__GLIBC__)
    if (host_bytes != 0) {
      // Freed extents below a live chunk stay in the arena, where glibc's
      // automatic trim of the heap top never reaches them.
      extents.clear();
      ::malloc_trim(0);
    }
#endif
  }

  // A staging buffer, allocated on first use and never initialized: only
  // the pages a transfer touches are faulted in. Waits while every buffer
  // is queued for writing.
  Buffer acquire()
  {
    std::unique_lock lock{mutex};
    changed.wait(lock, [&] {
      return failure != nullptr || !idle.empty() ||
             allocated < kWriteBuffers;
    });
    if (failure != nullptr) std::rethrow_exception(failure);
    if (!idle.empty()) {
      auto buffer = std::move(idle.back());
      idle.pop_back();
      return buffer;
    }
    ++allocated;
    lock.unlock();
    Buffer buffer{static_cast<std::byte*>(
        std::aligned_alloc(kAlignment, kStageBytes))};
    if (buffer == nullptr) {
      // Give the slot back, so a later append may allocate it again rather
      // than wait for a buffer that does not exist.
      {
        std::lock_guard relock{mutex};
        --allocated;
      }
      changed.notify_all();
      throw StatusError(CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
                        "host memory: allocate a spill file staging buffer");
    }
    return buffer;
  }

  void release(Buffer buffer)
  {
    {
      std::lock_guard lock{mutex};
      idle.push_back(std::move(buffer));
    }
    changed.notify_all();
  }

  void enqueue(Buffer buffer, std::uint64_t offset, std::uint64_t bytes)
  {
    {
      std::lock_guard lock{mutex};
      if (!writer.joinable()) writer = std::thread{[this] { write_queue(); }};
      queue.push_back({std::move(buffer), offset, bytes});
    }
    changed.notify_all();
  }

  // Queues the open staging buffer's bytes for writing.
  void flush()
  {
    if (open != nullptr) enqueue(std::move(open), open_offset, open_used);
  }

  // Waits for every queued write and reports the first failure.
  void drain()
  {
    std::unique_lock lock{mutex};
    changed.wait(lock, [&] {
      return failure != nullptr || (queue.empty() && !writing);
    });
    if (failure != nullptr) std::rethrow_exception(failure);
  }

  void write_queue() noexcept
  {
    std::unique_lock lock{mutex};
    while (true) {
      changed.wait(lock, [&] { return stopping || !queue.empty(); });
      if (stopping) return;
      auto job = std::move(queue.front());
      queue.pop_front();
      writing = true;
      lock.unlock();
      std::exception_ptr error;
      try {
        std::vector<Part> parts;
        split_into(parts, job.offset, job.bytes, job.buffer.get());
        transfer_parts(descriptor, parts, true);
      } catch (...) {
        error = std::current_exception();
      }
      lock.lock();
      writing = false;
      if (error != nullptr && failure == nullptr) failure = error;
      idle.push_back(std::move(job.buffer));
      changed.notify_all();
    }
  }

  struct Write final {
    Buffer buffer;
    std::uint64_t offset{};
    std::uint64_t bytes{};
  };

  // One appended byte range, held in host memory or at a file offset.
  struct Extent final {
    std::uint64_t offset{};
    std::uint64_t bytes{};
    std::unique_ptr<std::byte[]> host;
    std::uint64_t file_offset{};
  };

  SpillFileMode mode{};
  int descriptor{-1};
  std::uint64_t (*host_headroom)() noexcept {};
  std::chrono::milliseconds read_delay{};
  std::uint64_t size{};
  std::uint64_t logical_size{};
  std::uint64_t host_bytes{};
  std::vector<Extent> extents;
  std::uint64_t read{};
  double write_ms{};
  double read_ms{};
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<Buffer> idle;
  std::size_t allocated{};
  std::deque<Write> queue;
  bool writing{};
  bool stopping{};
  std::exception_ptr failure;
  // The staging buffer appends fill, holding file bytes
  // [open_offset, open_offset + open_used) with open_offset + open_used ==
  // size; written once full or before a read.
  Buffer open;
  std::uint64_t open_offset{};
  std::uint64_t open_used{};
  // Declared last: the writer thread only runs while every member it uses
  // is alive.
  std::thread writer;
};

SpillStore::SpillStore() : SpillStore(SpillStoreOptions{}) {}

SpillStore::SpillStore(SpillStoreOptions const& options)
    : state_(std::make_unique<State>(options))
{
}

SpillStore::~SpillStore() noexcept = default;

std::uint64_t SpillStore::append(void const* device, std::uint64_t bytes,
                                 ::cuda::stream_ref stream)
{
  auto const started = std::chrono::steady_clock::now();
  auto const logical = state_->logical_size;
  checked_add(logical, bytes, "spill extent");
  if (bytes != 0 && bytes <= state_->host_headroom()) {
    auto host = std::make_unique_for_overwrite<std::byte[]>(
        static_cast<std::size_t>(bytes));
    require_cuda(cudaMemcpyAsync(host.get(), device, static_cast<std::size_t>(bytes),
                                 cudaMemcpyDeviceToHost, stream.get()), "copy spill to host");
    synchronize(stream, "copy spill to host");
    state_->extents.push_back({logical, bytes, std::move(host), 0});
    state_->host_bytes += bytes;
    state_->logical_size = logical + bytes;
    state_->write_ms += elapsed_ms(started);
    return logical;
  }
  auto const offset = state_->size;
  checked_add(offset, align_up(bytes), "spill file extent");
  // Every append starts aligned; its last piece is padded to the alignment.
  // The padding bytes (stale staging contents) are write-only: reads fetch
  // aligned extents but copy only the segment's own bytes to the device.
  // Consecutive appends share staging buffers, so appends far smaller than
  // a buffer still reach the disk in buffer-sized writes.
  auto& state = *state_;
  for (std::uint64_t done = 0; done < bytes;) {
    if (state.open != nullptr && state.open_used == kStageBytes) state.flush();
    if (state.open == nullptr) {
      state.open = state.acquire();
      state.open_offset = state.size;
      state.open_used = 0;
    }
    auto const piece = std::min(kStageBytes - state.open_used, bytes - done);
    require_cuda(cudaMemcpyAsync(state.open.get() + state.open_used,
                                 static_cast<std::byte const*>(device) + done,
                                 static_cast<std::size_t>(piece), cudaMemcpyDeviceToHost,
                                 stream.get()), "stage spill file write");
    synchronize(stream, "stage spill file write");
    // A failed append leaves the bytes staged before the failure unused.
    state.open_used += align_up(piece);
    state.size = state.open_offset + state.open_used;
    done += piece;
  }
  state_->extents.push_back({logical, bytes, nullptr, offset});
  state_->logical_size = logical + bytes;
  state_->write_ms += elapsed_ms(started);
  return logical;
}

void SpillStore::read(std::span<Segment const> segments,
                     ::cuda::stream_ref stream)
{
  auto const drain_started = std::chrono::steady_clock::now();
  state_->flush();
  state_->drain();
  state_->write_ms += elapsed_ms(drain_started);
  auto const started = std::chrono::steady_clock::now();
  // Pack consecutive segment pieces into staging batches.
  struct Piece final {
    std::uint64_t extent_offset{};
    std::uint64_t extent_bytes{};
    std::uint64_t stage_offset{};
    std::uint64_t bytes{};
    std::byte* device{};
  };
  // Host extents copy directly; file extents gather into file segments.
  std::vector<Segment> file_segments;
  auto const& extents = state_->extents;
  bool queued = false;
  try {
    for (auto const& segment : segments) {
      if (segment.bytes == 0) continue;
      auto const found = std::upper_bound(
          extents.begin(), extents.end(), segment.offset,
          [](std::uint64_t offset, auto const& extent) {
            return offset < extent.offset;
          });
      if (segment.device == nullptr || found == extents.begin()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spill segment");
      }
      auto const& extent = *(found - 1);
      auto const within = segment.offset - extent.offset;
      if (within > extent.bytes || segment.bytes > extent.bytes - within) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spill segment");
      }
      if (extent.host != nullptr) {
        require_cuda(cudaMemcpyAsync(segment.device, extent.host.get() + within,
                                     static_cast<std::size_t>(segment.bytes), cudaMemcpyHostToDevice,
                                     stream.get()), "copy spill from host");
        queued = true;
        state_->read += segment.bytes;
      } else {
        file_segments.push_back(
            {extent.file_offset + within, segment.bytes, segment.device});
      }
    }
  } catch (...) {
    // Queued copies may still read the pageable host extents, which the
    // store frees once the exception has unwound its owner.
    if (queued) (void)cudaStreamSynchronize(stream.get());
    throw;
  }
  synchronize(stream, "copy spill from host");
  if (file_segments.empty()) {
    state_->read_ms += elapsed_ms(started);
    return;
  }
  std::vector<std::vector<Piece>> batches(1);
  std::uint64_t used{};
  for (auto const& segment : file_segments) {
    // Each piece reads the aligned file extent around its bytes into an
    // aligned place in the staging buffer.
    for (std::uint64_t done = 0; done < segment.bytes;) {
      auto const first = segment.offset + done;
      auto const extent_first = align_down(first);
      if (kStageBytes - used < 2 * kAlignment) {
        batches.emplace_back();
        used = 0;
      }
      auto const piece = std::min(segment.bytes - done,
                                  kStageBytes - used - (first - extent_first) -
                                      kAlignment);
      auto const extent = align_up(first + piece) - extent_first;
      batches.back().push_back({extent_first, extent,
                                used + (first - extent_first), piece,
                                static_cast<std::byte*>(segment.device) +
                                    done});
      used += extent;
      done += piece;
    }
  }
  auto fill = [this](std::vector<Piece> const& batch, std::byte* host) {
    if (state_->read_delay.count() != 0) {
      std::this_thread::sleep_for(state_->read_delay);
    }
    std::vector<Part> parts;
    for (auto const& piece : batch) {
      split_into(parts, piece.extent_offset, piece.extent_bytes,
                 host + align_down(piece.stage_offset));
    }
    transfer_parts(state_->descriptor, parts, false);
  };
  // The file reads of one staging buffer overlap the host-to-device copies
  // of the other.
  std::array<Buffer, 2> stages{state_->acquire(), state_->acquire()};
  std::future<void> filling;
  if (!batches.front().empty()) {
    filling = std::async(std::launch::async, fill,
                         std::cref(batches.front()), stages[0].get());
  }
  for (std::size_t index = 0; index < batches.size(); ++index) {
    if (!filling.valid()) break;
    filling.get();
    auto* host = stages[index % 2].get();
    if (index + 1 < batches.size()) {
      filling = std::async(std::launch::async, fill,
                           std::cref(batches[index + 1]),
                           stages[(index + 1) % 2].get());
    }
    for (auto const& piece : batches[index]) {
      if (auto const copied = cudaMemcpyAsync(piece.device, host + piece.stage_offset,
                                              static_cast<std::size_t>(piece.bytes),
                                              cudaMemcpyHostToDevice, stream.get());
          copied != cudaSuccess) {
        // Earlier pieces may still read this pageable stage; fence before
        // unwinding frees it.
        (void)cudaStreamSynchronize(stream.get());
        require_cuda(copied, "copy spill file read");
      }
      state_->read += piece.bytes;
    }
    // The staging buffer is refilled two batches later.
    synchronize(stream, "copy spill file read");
  }
  for (auto& stage : stages) state_->release(std::move(stage));
  state_->read_ms += elapsed_ms(started);
}

std::uint64_t SpillStore::bytes() const noexcept
{
  return state_->logical_size;
}

std::uint64_t SpillStore::host_bytes() const noexcept
{
  return state_->host_bytes;
}

std::uint64_t SpillStore::bytes_read() const noexcept { return state_->read; }

double SpillStore::write_ms() const noexcept { return state_->write_ms; }

double SpillStore::read_ms() const noexcept { return state_->read_ms; }

SpillFileMode SpillStore::file_mode() const noexcept { return state_->mode; }

}
