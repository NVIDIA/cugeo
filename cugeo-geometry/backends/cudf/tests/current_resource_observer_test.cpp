// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "test_support.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using fail_pop_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_diagnostic*);
using create_fn = cugeo_geometry_cudf_status (*)(std::uint64_t,
                                   cugeo_geometry_cudf_test_current_resource_observer**,
                                   cugeo_geometry_cudf_diagnostic*);
using telemetry_fn = cugeo_geometry_cudf_status (*)(
    cugeo_geometry_cudf_test_current_resource_observer const*,
    cugeo_geometry_cudf_test_current_resource_telemetry*, cugeo_geometry_cudf_diagnostic*);
using release_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_test_current_resource_observer*,
                                    cugeo_geometry_cudf_test_current_resource_telemetry*,
                                    cugeo_geometry_cudf_diagnostic*);

void check(bool condition, char const* message) {
  if (!condition) throw std::runtime_error{message};
}

void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error{cudaGetErrorString(status)};
}

void check_driver(CUresult status) {
  if (status != CUDA_SUCCESS) throw std::runtime_error{"CUDA driver failure"};
}

template <typename Function>
Function load(void* library, char const* symbol) {
  dlerror();
  auto* address = dlsym(library, symbol);
  auto const* error = dlerror();
  if (error != nullptr || address == nullptr) {
    throw std::runtime_error{error == nullptr ? symbol : error};
  }
  return reinterpret_cast<Function>(address);
}

void check_status(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diagnostic) {
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) return;
  throw std::runtime_error{diagnostic.message[0] == '\0'
                               ? "current-resource observer failure"
                               : diagnostic.message};
}

void check_live(cugeo_geometry_cudf_test_current_resource_telemetry const& telemetry) {
  check(telemetry.live_bytes == CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES,
        "sentinel live bytes differ");
  check(telemetry.peak_bytes == CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES,
        "sentinel peak bytes differ");
  check(telemetry.total_bytes == CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES,
        "sentinel total bytes differ");
  check(telemetry.live_allocations == 1, "sentinel live allocations differ");
  check(telemetry.peak_allocations == 1, "sentinel peak allocations differ");
  check(telemetry.total_allocations == 1,
        "sentinel total allocations differ");
  check(telemetry.sentinel_bytes == CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES,
        "sentinel extent differs");
}

}

int main() {
  void* library = dlopen(TEST_SUPPORT_LIBRARY_PATH, RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    std::cerr << dlerror() << '\n';
    return 1;
  }
  void* production = dlopen(PRODUCTION_LIBRARY_PATH, RTLD_NOW | RTLD_LOCAL);
  if (production == nullptr) {
    std::cerr << dlerror() << '\n';
    dlclose(library);
    return 1;
  }
  cudaStream_t stream{};
  CUcontext stream_context{};
  cugeo_geometry_cudf_test_current_resource_observer* observer{};
  release_fn release{};
  try {
    auto const fail_pop = load<fail_pop_fn>(
        library, "cugeo_geometry_cudf_test_consumer_context_fail_pop_once");
    auto const create = load<create_fn>(
        library, "cugeo_geometry_cudf_test_current_resource_observer_create");
    auto const telemetry = load<telemetry_fn>(
        library, "cugeo_geometry_cudf_test_current_resource_observer_telemetry");
    release = load<release_fn>(
        library, "cugeo_geometry_cudf_test_current_resource_observer_release");
    check_cuda(cudaSetDevice(0));
    check_driver(cuCtxGetCurrent(&stream_context));
    check(stream_context != nullptr, "stream context missing");
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check_driver(cuCtxSetCurrent(nullptr));

    auto const consumer_stream =
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(stream));

    // A failed call leaves its outputs NULL (C API rule), so a failed pop
    // publishes no observer and leaves no context current.
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    check_status(fail_pop(&diagnostic), diagnostic);
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    check(create(consumer_stream, &observer, &diagnostic) ==
              CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "failed consumer pop status differs");
    check(observer == nullptr, "failed create published an observer");
    CUcontext current{};
    check_driver(cuCtxGetCurrent(&current));
    check(current == nullptr, "failed create left a context current");

    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    check_status(create(consumer_stream, &observer, &diagnostic), diagnostic);
    check(observer != nullptr, "current-resource observer missing");

    auto live = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_test_current_resource_telemetry);
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    check_status(telemetry(observer, &live, &diagnostic), diagnostic);
    check_live(live);

    auto final = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_test_current_resource_telemetry);
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const release_status = release(observer, &final, &diagnostic);
    observer = nullptr;
    if (release_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      std::cerr << "release counters: live=" << final.live_bytes
                << " peak=" << final.peak_bytes
                << " total=" << final.total_bytes
                << " allocations=" << final.live_allocations << '/'
                << final.peak_allocations << '/' << final.total_allocations
                << '\n';
    }
    check_status(release_status, diagnostic);
    check(final.live_bytes == 0, "sentinel bytes did not retire");
    check(final.peak_bytes == CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES,
          "retired peak bytes differ");
    check(final.total_bytes == CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES,
          "retired total bytes differ");
    check(final.live_allocations == 0, "sentinel allocation did not retire");
    check(final.peak_allocations == 1, "retired peak allocations differ");
    check(final.total_allocations == 1, "retired total allocations differ");
    check(final.sentinel_bytes == CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES,
          "retired sentinel extent differs");

    check_driver(cuCtxSetCurrent(stream_context));
    check_cuda(cudaStreamDestroy(stream));
    check_driver(cuCtxSetCurrent(nullptr));
    stream = nullptr;
    dlclose(library);
    dlclose(production);
    std::cout << "current-resource observer accounting passed\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    if (observer != nullptr && release != nullptr) {
      auto final = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_test_current_resource_telemetry);
      auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
      (void)release(observer, &final, &diagnostic);
    }
    if (stream != nullptr && stream_context != nullptr &&
        cuCtxSetCurrent(stream_context) == CUDA_SUCCESS) {
      (void)cudaStreamDestroy(stream);
      (void)cuCtxSetCurrent(nullptr);
    }
    dlclose(library);
    dlclose(production);
    return 1;
  }
}
