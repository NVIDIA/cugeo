// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/proj.hpp>

#include <atomic>
#include <cassert>
#include <cstdlib>
#include <memory>
#include <new>

extern "C" uint32_t cugeo_proj_abi_version(void) {
  return CUGEO_PROJ_ABI_VERSION;
}

namespace {
std::atomic<std::size_t> allocation_count{0};
}

void* operator new(std::size_t size) {
  allocation_count.fetch_add(1, std::memory_order_relaxed);
  if (void* value = std::malloc(size == 0 ? 1 : size)) return value;
  throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
  return ::operator new(size);
}

void operator delete(void* value) noexcept { std::free(value); }
void operator delete[](void* value) noexcept { std::free(value); }
void operator delete(void* value, std::size_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t) noexcept { std::free(value); }

extern "C" cugeo_proj_error_code cugeo_proj_enqueue(
    const cugeo_proj_prepared*, cugeo_proj_workspace*, const cugeo_proj_transform_io*,
    uintptr_t, cugeo_proj_execution** output, cugeo_proj_error*) {
  *output = reinterpret_cast<cugeo_proj_execution*>(0x3);
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_execution_wait(cugeo_proj_execution*,
                                                       cugeo_proj_error*) {
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_execution_release(cugeo_proj_execution*) {}

int main() {
  double input_x = 0.0;
  double input_y = 0.0;
  double output_x = 0.0;
  double output_y = 0.0;
  cugeo::proj::row_status status = cugeo::proj::row_status::numerical_failure;
  const cugeo::proj::device_transform_io io{
      cugeo::proj::device_input_buffer(&input_x, sizeof(double), 0, sizeof(double), 1),
      cugeo::proj::device_input_buffer(&input_y, sizeof(double), 0, sizeof(double), 1),
      cugeo::proj::device_output_buffer(&output_x, sizeof(double), 0, sizeof(double), 1),
      cugeo::proj::device_output_buffer(&output_y, sizeof(double), 0, sizeof(double), 1),
      {}, {}, cugeo::proj::status_buffer(&status, sizeof(status), 0, sizeof(status), 1), {}};
  auto owner = std::make_shared<int>(42);
  cugeo::proj::resource_lease lease;
  lease.retain(owner);
  const cugeo::proj::prepared_transform_ref prepared(
      reinterpret_cast<const cugeo_proj_prepared*>(0x1));
  const cugeo::proj::workspace_ref workspace(
      reinterpret_cast<cugeo_proj_workspace*>(0x2));
  const auto before = allocation_count.load(std::memory_order_relaxed);
  auto execution = prepared.enqueue(workspace, io, cugeo::proj::cuda_stream_ref(7),
                                    std::move(lease));
  const auto after = allocation_count.load(std::memory_order_relaxed);
  assert(after == before);
  execution.wait();
  return 0;
}
