// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>

namespace cugeo::raster::cufile_internal {

template <typename DeregisterHandle, typename DeregisterBuffer,
          typename RestoreContext>
inline void cleanup_registered_resources(
    bool &handle_registered, bool &buffer_registered, bool context_switched,
    DeregisterHandle deregister_handle, DeregisterBuffer deregister_buffer,
    RestoreContext restore_context) noexcept {
  if (handle_registered) {
    if (!deregister_handle()) std::abort();
    handle_registered = false;
  }
  if (buffer_registered) {
    // Returning ownership while registration might still be live would leave
    // the caller with an untracked cuFile lease. There is no retry handle.
    if (!deregister_buffer()) std::abort();
    buffer_registered = false;
  }
  // Returning under the destination context would corrupt caller state. Match
  // the other cugeo-raster CUDA owners and terminate when restoration is unproven.
  if (context_switched && !restore_context()) std::abort();
}

}  // namespace cugeo::raster::cufile_internal
