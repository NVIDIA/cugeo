// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda/stream_ref>

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>

namespace cugeo::geometry::cudf::detail {

// Append-only spill storage for device data that a stage cannot keep within
// its device budget. Each append lands in one of two tiers, chosen when it is
// made:
// - host memory, while the host's available memory (MemAvailable) stays above
//   a headroom of max(total / 8, 2 GiB) after it, and so does what every
//   cgroup v2 memory.max over the process leaves (the group's charge less
//   its page cache; headroom max(limit / 8, 2 GiB));
// - otherwise an anonymous file (O_TMPFILE, or unlinked at birth) in the
//   process temporary directory (TMPDIR, else /tmp), written with direct I/O
//   where the filesystem allows. It disappears with its descriptor.
// File appends fill bounded host staging buffers, consecutive appends
// sharing one, and a background thread writes each buffer once it is full or
// a read needs its bytes, so the producer runs ahead of the disk and small
// appends reach it in large writes; reads split into parallel preads.
//
// Destroying a store that held host extents frees them and then returns the
// process's free heap memory to the operating system (glibc malloc_trim(0),
// once): on a device that shares host memory, free chunks the process keeps
// count as used device memory for every later budget. Without glibc there
// is no trim.
//
// Offsets are logical positions in the sequence of appended bytes. A read
// segment lies within one append. Disk exhaustion (ENOSPC/EDQUOT) and a
// failed host-tier allocation report CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, a file staging
// buffer the host cannot allocate CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED; other I/O
// failures are internal.
// How the spill file is opened. kAny tries O_TMPFILE with direct I/O, then
// buffered O_TMPFILE, then a named file unlinked at birth; kBuffered starts
// at the second step and kNamed at the third, so tests run the buffered
// paths on any filesystem.
enum class SpillFileOpen : std::uint8_t { kAny, kBuffered, kNamed };
// The host memory left for everything else out of `total` host bytes:
// max(total / 8, 2 GiB), the host tier's headroom.
[[nodiscard]] std::uint64_t host_memory_reserve(std::uint64_t total) noexcept;
// The file a store opened: direct-I/O O_TMPFILE, buffered O_TMPFILE, or a
// buffered named file unlinked at birth.
enum class SpillFileMode : std::uint8_t { kDirect, kBuffered, kNamed };

struct SpillStoreOptions final {
  // The host bytes a spill may still take; nullptr measures /proc/meminfo
  // and the cgroup limits as described below.
  std::uint64_t (*host_headroom)() noexcept = nullptr;
  SpillFileOpen file_open = SpillFileOpen::kAny;
  // Tests only: every file read of a staging batch first waits this long,
  // so a copy that does not wait for its batch's read copies stale bytes.
  std::chrono::milliseconds read_delay{};
};

class SpillStore final {
 public:
  struct Segment final {
    std::uint64_t offset{};
    std::uint64_t bytes{};
    void* device{};
  };

  // Opens the spill file. Focused tests pass options to place appends in
  // either tier and to choose the file's open path.
  SpillStore();
  explicit SpillStore(SpillStoreOptions const& options);
  SpillStore(SpillStore const&) = delete;
  SpillStore& operator=(SpillStore const&) = delete;
  ~SpillStore() noexcept;

  // Appends `bytes` of device data ordered on `stream` and returns its
  // offset. Returns once the device bytes have been copied out.
  std::uint64_t append(void const* device, std::uint64_t bytes,
                       ::cuda::stream_ref stream);
  // Copies every segment to its device destination on `stream` and returns
  // once the copies are complete. A segment outside the appended bytes, or a
  // CUDA failure while host-extent copies are queued, throws only after
  // `stream` has been synchronized, so the store may be destroyed at once.
  void read(std::span<Segment const> segments, ::cuda::stream_ref stream);

  // Bytes appended, the part of them held in host memory, and bytes read.
  [[nodiscard]] std::uint64_t bytes() const noexcept;
  [[nodiscard]] std::uint64_t host_bytes() const noexcept;
  [[nodiscard]] std::uint64_t bytes_read() const noexcept;
  // Time the producer spent appending (including waits for the disk) and
  // reading.
  [[nodiscard]] double write_ms() const noexcept;
  [[nodiscard]] double read_ms() const noexcept;
  [[nodiscard]] SpillFileMode file_mode() const noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}
