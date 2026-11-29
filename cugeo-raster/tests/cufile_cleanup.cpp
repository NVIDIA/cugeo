// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "kernels/io/cufile_cleanup.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdlib>

namespace {

enum class Failure { None, Handle, Buffer, Context };

void exercise(Failure failure, bool handle, bool buffer, bool switched) {
  const int expected_handle_calls = handle ? 1 : 0;
  const int expected_buffer_calls = buffer ? 1 : 0;
  const int expected_context_calls = switched ? 1 : 0;
  int handle_calls = 0;
  int buffer_calls = 0;
  int context_calls = 0;
  cugeo::raster::cufile_internal::cleanup_registered_resources(
      handle, buffer, switched,
      [&]() {
        ++handle_calls;
        return failure != Failure::Handle;
      },
      [&]() {
        ++buffer_calls;
        return failure != Failure::Buffer;
      },
      [&]() {
        ++context_calls;
        return failure != Failure::Context;
      });
  if (handle || buffer || handle_calls != expected_handle_calls ||
      buffer_calls != expected_buffer_calls ||
      context_calls != expected_context_calls)
    std::abort();
}

bool aborts(Failure failure, bool handle, bool buffer, bool switched) {
  const pid_t child = fork();
  if (child < 0) std::abort();
  if (child == 0) {
    exercise(failure, handle, buffer, switched);
    _exit(0);
  }
  int status = 0;
  if (waitpid(child, &status, 0) != child) std::abort();
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

}  // namespace

int main() {
  exercise(Failure::None, true, true, true);
  // A failed handle registration owns only the buffer registration. Cleanup
  // must not deregister the null/uninitialized handle output.
  exercise(Failure::None, false, true, true);
  if (!aborts(Failure::Handle, true, true, true)) return 1;
  if (!aborts(Failure::Buffer, true, true, true)) return 2;
  if (!aborts(Failure::Context, true, true, true)) return 3;
  // Context restoration is terminal even on an exit before registration.
  if (!aborts(Failure::Context, false, false, true)) return 4;
  return 0;
}
