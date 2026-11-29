// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// cugeo::proj::device_resource: plan, frame and geocentric preparation and
// workspaces allocate from a C++ allocator, exhaustion and other allocator
// failures map to their error codes, and the allocator outlives its users.
// When the wrapper cannot allocate its shared state, the native resource is
// released exactly once.
//
// Defines cugeo_proj_device_resource_create and _release, which interpose the
// library's, and replaces the global operator new to fail on request.
#include <cugeo/proj/frame.hpp>
#include <cugeo/proj/geocentric.hpp>
#include <cugeo/proj/proj.hpp>
#include "../support/cuda_harness.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

namespace {

using cugeo_proj_test::check_cuda;

[[noreturn]] void fail(const std::string& message) {
  std::fprintf(stderr, "C++ device resource runtime failure: %s\n", message.c_str());
  std::exit(1);
}

std::atomic<bool> fail_after_create{false};
std::atomic<bool> fail_next_new{false};
std::atomic<int> watched_releases{-1};

template <typename Function>
Function next_symbol(const char* name) {
  void* symbol = dlsym(RTLD_NEXT, name);
  if (symbol == nullptr) fail(std::string("resolve ") + name);
  return reinterpret_cast<Function>(symbol);
}

}  // namespace

// nvcc treats a global operator new as host and device code, so the
// replacements are given the Itanium names of operator new(size_t) and the
// matching operator delete overloads.
extern "C" void* replace_operator_new(std::size_t bytes) __asm__("_Znwm");
extern "C" void replace_operator_delete(void* pointer) noexcept __asm__("_ZdlPv");
extern "C" void replace_operator_sized_delete(void* pointer, std::size_t) noexcept
    __asm__("_ZdlPvm");

extern "C" void* replace_operator_new(std::size_t bytes) {
  if (fail_next_new.exchange(false)) throw std::bad_alloc();
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc();
}
extern "C" void replace_operator_delete(void* pointer) noexcept { std::free(pointer); }
extern "C" void replace_operator_sized_delete(void* pointer, std::size_t) noexcept {
  std::free(pointer);
}

// After a successful create, fail the wrapper's next allocation: the
// shared_ptr control block that adopts the handle.
extern "C" cugeo_proj_error_code cugeo_proj_device_resource_create(
    const cugeo_proj_device_resource_options* options,
    size_t memory_budget_bytes, size_t retained_input_bytes,
    cugeo_proj_preparation_info *memory_info,  cugeo_proj_device_resource** out,
    cugeo_proj_error* error) {
  static const auto next = next_symbol<decltype(&cugeo_proj_device_resource_create)>(
      "cugeo_proj_device_resource_create");
  const auto result = next(options, memory_budget_bytes, retained_input_bytes,
                           memory_info, out, error);
  if (result == CUGEO_PROJ_SUCCESS && fail_after_create.exchange(false)) fail_next_new = true;
  return result;
}

// Fails before a second release reaches the library, which would read a
// freed resource.
extern "C" void cugeo_proj_device_resource_release(cugeo_proj_device_resource* resource) {
  static const auto next = next_symbol<decltype(&cugeo_proj_device_resource_release)>(
      "cugeo_proj_device_resource_release");
  if (resource != nullptr && watched_releases.load() >= 0 && ++watched_releases > 1)
    fail("the native resource was released twice");
  next(resource);
}

namespace {

enum class failure { none, exhausted, fault };

struct stream_allocator {
  std::mutex mutex;
  std::map<void*, std::size_t> live;
  std::size_t allocations = 0;
  failure mode = failure::none;

  void* allocate(std::size_t bytes, std::size_t alignment, std::uintptr_t stream) {
    if (mode == failure::exhausted) throw std::bad_alloc();
    if (mode == failure::fault) throw std::runtime_error("allocator fault");
    if (alignment != CUGEO_PROJ_DEVICE_ALIGNMENT) fail("allocate alignment");
    void* pointer = nullptr;
    if (cudaMallocAsync(&pointer, bytes, reinterpret_cast<cudaStream_t>(stream)) !=
        cudaSuccess)
      throw std::bad_alloc();
    const std::lock_guard<std::mutex> lock(mutex);
    live.emplace(pointer, bytes);
    ++allocations;
    return pointer;
  }

  void deallocate(void* pointer, std::size_t bytes, std::size_t,
                  std::uintptr_t stream) noexcept {
    const std::lock_guard<std::mutex> lock(mutex);
    const auto found = live.find(pointer);
    if (found == live.end() || found->second != bytes) fail("deallocate does not match allocate");
    live.erase(found);
    cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream));
  }

  std::size_t live_count() {
    const std::lock_guard<std::mutex> lock(mutex);
    return live.size();
  }
};

template <typename Call>
cugeo::proj::error_code code_of(Call&& call) {
  try {
    call();
  } catch (const cugeo::proj::error& error) {
    return error.code();
  }
  return cugeo::proj::error_code::success;
}

std::atomic<int> release_callbacks{0};

cugeo_proj_error_code refuse_allocate(void*, std::size_t, std::size_t, std::uintptr_t,
                                      void**) {
  return CUGEO_PROJ_OUT_OF_MEMORY;
}
void ignore_deallocate(void*, void*, std::size_t, std::size_t, std::uintptr_t) {}
void count_release(void*) { ++release_callbacks; }

template <typename Construct>
void expect_one_release_when_adoption_fails(const char* label, Construct construct) {
  watched_releases = 0;
  fail_after_create = true;
  bool threw = false;
  try {
    construct();
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  if (!threw) fail(std::string(label) + ": a failed adoption did not throw std::bad_alloc");
  if (fail_after_create || fail_next_new) fail(std::string(label) + ": nothing failed");
  if (watched_releases != 1)
    fail(std::string(label) + ": the native resource was released " +
         std::to_string(watched_releases.load()) + " times");
  watched_releases = -1;
}

void run_failed_adoption(CUcontext native_context, cudaStream_t native_stream,
                         const cugeo::proj::cuda_context_ref context,
                         const cugeo::proj::cuda_stream_ref stream) {
  cugeo_proj_device_resource_options options{};
  options.abi_size = sizeof(options);
  options.allocate = refuse_allocate;
  options.deallocate = ignore_deallocate;
  options.release = count_release;
  options.cuda_context = reinterpret_cast<std::uintptr_t>(native_context);
  options.stream = reinterpret_cast<std::uintptr_t>(native_stream);
  expect_one_release_when_adoption_fails(
      "options", [&] { const cugeo::proj::device_resource resource(options); });
  if (release_callbacks != 1) fail("options: the release callback did not run once");

  auto allocator = std::make_shared<stream_allocator>();
  std::weak_ptr<stream_allocator> watched = allocator;
  expect_one_release_when_adoption_fails("allocator", [&] {
    const cugeo::proj::device_resource resource(std::move(allocator), context, stream);
  });
  if (!watched.expired()) fail("allocator: a failed adoption kept the allocator");
}

}  // namespace

int main() {
  const cugeo_proj_test::FailureScope scope("C++ device resource runtime failure:");
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("CUDA device unavailable: C++ device resource runtime UNTESTED");
    return 77;
  }
  check_cuda(cudaFree(nullptr), "CUDA context initialization");
  CUcontext native_context = nullptr;
  if (cuCtxGetCurrent(&native_context) != CUDA_SUCCESS || native_context == nullptr)
    fail("CUDA did not provide a current context");
  cudaStream_t native_stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&native_stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags");
  const cugeo::proj::cuda_context_ref context(reinterpret_cast<std::uintptr_t>(native_context));
  const cugeo::proj::cuda_stream_ref stream(reinterpret_cast<std::uintptr_t>(native_stream));

  if (cugeo::proj::device_resource().native_handle() != nullptr)
    fail("a default device_resource is not the built-in allocator");
  run_failed_adoption(native_context, native_stream, context, stream);

  auto allocator = std::make_shared<stream_allocator>();
  std::weak_ptr<stream_allocator> watched = allocator;
  {
    const cugeo::proj::device_resource resource(allocator, context, stream);
    allocator.reset();
    if (watched.expired()) fail("the resource does not keep its allocator");
    auto& counter = *watched.lock();

    auto plan = cugeo::proj::plan::from_epsg(32631, 3857);
    {
      const auto prepared = plan.prepare(context, resource);
      const std::size_t prepared_allocations = counter.allocations;
      if (prepared_allocations == 0) fail("plan preparation took nothing from the resource");
      const auto workspace = prepared.make_workspace(64);
      if (counter.allocations == prepared_allocations)
        fail("a composed workspace took nothing from the resource");
    }
    if (counter.live_count() != 0) fail("plan allocations outlived their users");

    auto frame = cugeo::proj::frame_plan::create(cugeo::proj::frame_profile::qatar_grid_to_utm39n);
    std::size_t before = counter.allocations;
    {
      const auto prepared = frame.prepare(context, resource);
      const auto workspace = prepared.make_workspace(64);
      if (counter.allocations == before) fail("frame took nothing from the resource");
    }
    auto geocentric =
        cugeo::proj::geocentric_plan::create(cugeo::proj::geocentric_profile::utm31n_height_zero);
    before = counter.allocations;
    {
      const auto prepared = geocentric.prepare(context, resource);
      const auto workspace = prepared.make_workspace(64);
      if (counter.allocations == before) fail("geocentric took nothing from the resource");
    }
    if (counter.live_count() != 0) fail("allocations outlived their users");

    counter.mode = failure::exhausted;
    if (code_of([&] { static_cast<void>(plan.prepare(context, resource)); }) !=
        cugeo::proj::error_code::out_of_memory)
      fail("std::bad_alloc is not out_of_memory");
    counter.mode = failure::fault;
    if (code_of([&] { static_cast<void>(plan.prepare(context, resource)); }) !=
        cugeo::proj::error_code::cuda_error)
      fail("another allocator exception is not cuda_error");
    counter.mode = failure::none;
    if (counter.live_count() != 0) fail("a failed preparation left an allocation");
  }
  if (!watched.expired()) fail("the allocator outlived the last resource user");

  if (code_of([&] {
        cugeo::proj::device_resource(std::make_shared<stream_allocator>(), context,
                                     cugeo::proj::cuda_stream_ref(0));
      }) != cugeo::proj::error_code::invalid_argument)
    fail("a resource on the NULL stream was accepted");

  check_cuda(cudaStreamDestroy(native_stream), "cudaStreamDestroy");
  std::puts("C++ device resource runtime: PASS");
  return 0;
}
