// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Which threads are inside a call of this library's, and on which CUDA
// device: the pinned-host fallback (pinned_host_fallback.hpp) serves only
// this library's libcudf staging on a device without pageable memory access,
// and tells it from other callers' by this mark.
//
// boundary() (api_boundary.hpp), which every status-returning entry point
// runs its work in, marks the thread for the whole call, with the device
// left to the thread's current CUDA context (the call's context is current
// whenever it runs libcudf work); NativePrimaryContextScope narrows the mark
// to its context's device. Marks nest and restore the enclosing one. Header
// only: every image and test executable that compiles a boundary has its own
// mark, as it has its own fallback.

namespace cugeo::geometry::cudf::detail {

// Outside every call of this library's.
inline constexpr int kOutsideStagingCall = -2;
// Inside a call; the device is the thread's current CUDA device.
inline constexpr int kStagingCallCurrentDevice = -1;

inline thread_local int staging_call_mark = kOutsideStagingCall;

// kOutsideStagingCall, kStagingCallCurrentDevice, or the CUDA device ordinal
// of the innermost call that named one.
[[nodiscard]] inline int staging_call_device() noexcept { return staging_call_mark; }

[[nodiscard]] inline bool inside_staging_call() noexcept {
  return staging_call_mark != kOutsideStagingCall;
}

// Marks the calling thread as inside a call of this library's on `device`
// (an ordinal, or kStagingCallCurrentDevice) for its lifetime.
class StagingCallBinding final {
 public:
  explicit StagingCallBinding(int device) noexcept : previous_(staging_call_mark) {
    staging_call_mark = device;
  }
  StagingCallBinding(StagingCallBinding const&) = delete;
  StagingCallBinding& operator=(StagingCallBinding const&) = delete;
  ~StagingCallBinding() noexcept { release(); }

  void release() noexcept {
    if (!active_) return;
    staging_call_mark = previous_;
    active_ = false;
  }

 private:
  int previous_;
  bool active_{true};
};

}
