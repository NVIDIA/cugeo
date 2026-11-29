// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"

#include <atomic>
#include <cassert>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

struct State { std::atomic<unsigned> calls{}; };

void release_state(void* opaque) {
  auto& state = *static_cast<State*>(opaque);
  state.calls.fetch_add(1, std::memory_order_relaxed);
  cugeo_geometry_cudf_build_identity_info output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
  cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  (void)cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &output, &diagnostic);
}

void throwing_release(void*) { throw 7; }

}

int main() {
  auto identity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
  auto discovery_diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo_geometry_cudf_get_build_identity(reinterpret_cast<uint8_t const*>(CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST),
      64, &identity, &discovery_diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  State state;
  cugeo_geometry_cudf_external_owner_desc descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
  descriptor.state = &state;
  descriptor.release = release_state;
  cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_external_owner* owner = nullptr;
  assert(cugeo_geometry_cudf_external_owner_create(&descriptor, &owner, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(owner != nullptr);

  constexpr unsigned threads = 8;
  constexpr unsigned iterations = 10000;
  cugeo_geometry_cudf_external_owner_retain(owner);  // anchor
  std::vector<std::thread> workers;
  for (unsigned i = 0; i < threads; ++i) {
    workers.emplace_back([&] {
      for (unsigned j = 0; j < iterations; ++j) {
        cugeo_geometry_cudf_external_owner_retain(owner);
        cugeo_geometry_cudf_external_owner_release(owner);
      }
    });
  }
  for (auto& worker : workers) worker.join();
  assert(state.calls.load() == 0);
  cugeo_geometry_cudf_external_owner_release(owner);
  cugeo_geometry_cudf_external_owner_release(owner);
  assert(state.calls.load() == 1);

#if defined(__unix__) || defined(__APPLE__)
  State fork_state;
  descriptor.state = &fork_state;
  descriptor.release = release_state;
  owner = nullptr;
  assert(cugeo_geometry_cudf_external_owner_create(&descriptor, &owner, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(owner != nullptr);
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    cugeo_geometry_cudf_external_owner_retain(owner);
    cugeo_geometry_cudf_external_owner_release(owner);
    cugeo_geometry_cudf_external_owner_release(owner);
    _exit(fork_state.calls.load(std::memory_order_relaxed) == 0 ? 0 : 81);
  }
  int child_status = 0;
  assert(waitpid(child, &child_status, 0) == child);
  assert(WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
  assert(fork_state.calls.load(std::memory_order_relaxed) == 0);
  cugeo_geometry_cudf_external_owner_release(owner);
  assert(fork_state.calls.load(std::memory_order_relaxed) == 1);
#endif

  for (auto& reserved : descriptor.reserved) {
    reserved = 1;
    owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(1);
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(cugeo_geometry_cudf_external_owner_create(&descriptor, &owner, &diagnostic) ==
           CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
    assert(owner == nullptr && state.calls.load() == 1);
    reserved = 0;
  }

  descriptor.release = nullptr;
  assert(cugeo_geometry_cudf_external_owner_create(&descriptor, &owner, nullptr) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(owner == nullptr);

  descriptor.release = release_state;
  descriptor.struct_size -= 1;
  assert(cugeo_geometry_cudf_external_owner_create(&descriptor, &owner, nullptr) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(owner == nullptr);
  descriptor.struct_size = sizeof(descriptor);
  descriptor.struct_size += 1;
  assert(cugeo_geometry_cudf_external_owner_create(&descriptor, &owner, nullptr) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(owner == nullptr);

  descriptor.struct_size = sizeof(descriptor);
  descriptor.state = nullptr;
  descriptor.release = throwing_release;
  assert(cugeo_geometry_cudf_external_owner_create(&descriptor, &owner, nullptr) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(owner != nullptr);
  cugeo_geometry_cudf_external_owner_release(owner);

  cugeo_geometry_cudf_external_owner_retain(nullptr);
  cugeo_geometry_cudf_external_owner_release(nullptr);
}
