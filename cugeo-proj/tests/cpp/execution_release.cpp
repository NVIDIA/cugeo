// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernels/cuda/common/execution_release.hpp"

#include <cassert>
#include <atomic>
#include <cstdint>

struct GeocentricExecution {
  std::atomic<bool> busy{true};
  bool captured{true};
  void *stream{reinterpret_cast<void *>(std::uintptr_t{1})};
};

struct FrameExecution {
  std::atomic<bool> busy{true};
  bool captured{true};
  void *stream{reinterpret_cast<void *>(std::uintptr_t{2})};
};

template <typename Execution>
void check_failed_wait_releases_ownership() {
  Execution execution;
  bool waited = false;
  cugeo_proj_cuda_detail::release_execution(&execution, [&](Execution *) {
    waited = true;
    return 7;
  });
  assert(waited);
  assert(!execution.busy.load());
  assert(!execution.captured);
  assert(execution.stream == nullptr);
}

int main() {
  check_failed_wait_releases_ownership<GeocentricExecution>();
  check_failed_wait_releases_ownership<FrameExecution>();
}
