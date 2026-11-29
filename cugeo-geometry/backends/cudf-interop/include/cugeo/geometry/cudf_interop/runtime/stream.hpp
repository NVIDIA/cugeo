// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: device-side ordering between an engine's streams, the host wait that
// keeps storage alive past the reads enqueued on it when a call unwinds, and
// the stream-ordered retention that keeps it alive until the stream passes
// those reads.
// Does not own: stream creation or lifetime.
#pragma once
#include <cuda.h>
#include <cuda/stream_ref>
#include <deque>
#include <memory>

namespace cugeo::geometry::cudf_interop {
// Orders work enqueued on consumer after this call behind all work enqueued
// on producer before it, through a driver event, without blocking the host.
// The current CUDA context must own both streams. Throws driver_error
// (a std::runtime_error) retaining the first failed CUresult. After event
// creation, destruction is attempted on every path, including record/wait
// failure; a destruction failure is reported only if record and wait succeeded.
void wait_for(::cuda::stream_ref consumer, ::cuda::stream_ref producer);

// Synchronizes stream when an exception leaves the guard's scope, so storage
// released during the unwind outlives the work already enqueued to read it.
// The wait's own error is ignored: the exception in flight is the one
// reported. A scope left normally does not wait. Not copyable.
class wait_on_unwind final {
 public:
  explicit wait_on_unwind(::cuda::stream_ref stream) noexcept;
  wait_on_unwind(const wait_on_unwind&) = delete;
  wait_on_unwind& operator=(const wait_on_unwind&) = delete;
  ~wait_on_unwind();

 private:
  ::cuda::stream_ref stream_;
  int exceptions_;
};

// Keeps host-owned storage alive until the device work that reads it
// completes, without waiting for that work. retain records a driver event
// after the work enqueued on a stream so far and holds the owner until that
// event completes; each retain first releases the owners whose events have
// completed (a non-blocking query followed by confirmation of that completed
// event), oldest first. The destructor waits for
// each pending event, then releases its owner. Releasing an owner runs its
// destructor on the calling thread, which blocks when that frees
// synchronously (a cudaFree, say). When the event cannot be
// created or recorded, retain synchronizes the stream and releases the owner
// at once. An owner whose event or stream cannot be waited for (a sticky
// device error) is kept for the process lifetime rather than freed under
// work that may still read it. The current CUDA context must own every
// retained stream, and be current when the object is destroyed. Not copyable;
// not thread-safe.
class stream_retention final {
 public:
  stream_retention() = default;
  stream_retention(const stream_retention&) = delete;
  stream_retention& operator=(const stream_retention&) = delete;
  ~stream_retention();

  // Holds owner until the work enqueued on stream before this call completes.
  // A null owner is ignored.
  void retain(::cuda::stream_ref stream, std::shared_ptr<const void> owner) noexcept;
  // Releases the owners whose events have completed, oldest first; stops at
  // the first pending one.
  void release_completed() noexcept;
  // The owners still held.
  [[nodiscard]] std::size_t pending() const noexcept { return held_.size(); }

 private:
  struct held final {
    CUevent event;
    std::shared_ptr<const void> owner;
  };
  std::deque<held> held_;
};
} // namespace cugeo::geometry::cudf_interop
