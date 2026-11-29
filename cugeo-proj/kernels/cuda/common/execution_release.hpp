// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace cugeo_proj_cuda_detail {

// A synchronization error still settles execution ownership. The caller can
// report the wait error before release, but release itself has no error return.
template <typename Execution, typename Wait>
void release_execution(Execution *execution, Wait wait) {
  if (execution == nullptr || !execution->busy.load()) return;
  (void)wait(execution);
  execution->captured = false;
  execution->stream = nullptr;
  execution->busy.store(false);
}

}  // namespace cugeo_proj_cuda_detail
