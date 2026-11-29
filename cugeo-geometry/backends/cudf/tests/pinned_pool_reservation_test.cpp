// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Context creation against libcudf's default pinned pool when its
// reservation fails or libcudf rejects its sizes: the outcome is a wrapped
// pool-less resource, CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED or CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
// never device exhaustion and never an unwrapped context. One mode per run,
// with its environment (pinned_pool_reservation_test.runtime.cmake):
//
//   env          LIBCUDF_PINNED_POOL_SIZE=LIBCUDF_PINNED_POOL_MAX_SIZE=2^60
//   configured   neither set
//   rejected     LIBCUDF_PINNED_POOL_MAX_SIZE=4096
//   invalid-env  LIBCUDF_PINNED_POOL_SIZE=8192, LIBCUDF_PINNED_POOL_MAX_SIZE=4096
//   construction-retry / construction-failure clear both pool variables and
//     require LD_PRELOAD of the construction-fault module. It refuses requested
//     construction and, in failure mode, pool-less construction inside libcudf.
//
// The image is loaded with dlopen so libcudf's process state is this test's
// alone; one mode per process, since libcudf creates its default resource
// once per process.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/sdk_identity.hpp"
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>

namespace {

using build_identity_fn = decltype(&cugeo_geometry_cudf_get_build_identity);
using context_create_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_context_desc const*, cugeo_geometry_cudf_context**,
                                           cugeo_geometry_cudf_diagnostic*);
using context_release_fn = void (*)(cugeo_geometry_cudf_context*);
using staging_get_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_pinned_host_staging_info*, cugeo_geometry_cudf_diagnostic*);
using pool_size_set_fn = cugeo_geometry_cudf_status (*)(std::uint64_t, cugeo_geometry_cudf_diagnostic*);

constexpr std::uint64_t kMiB = 1024 * 1024;
// Sizes no host can pin: the pool's initial reservation fails at once,
// pinning nothing.
constexpr char kEnvironmentSize[] = "1152921504606846976";  // 2^60
constexpr std::uint64_t kConfiguredSize = std::uint64_t{1} << 59;

void expect(bool condition, char const* message) {
  if (!condition) {
    std::fprintf(stderr, "pinned_pool_reservation_test: %s\n", message);
    std::exit(1);
  }
}

template <class Function>
Function symbol(void* image, char const* name) {
  auto* address = ::dlsym(image, name);
  expect(address != nullptr, name);
  return reinterpret_cast<Function>(address);
}

struct Api {
  void* image{::dlopen(TEST_LIBRARY_PATH, RTLD_NOW | RTLD_LOCAL)};
  build_identity_fn build_identity{};
  context_create_fn context_create{};
  context_release_fn context_release{};
  staging_get_fn staging_get{};
  pool_size_set_fn pool_size_set{};

  Api() {
    expect(image != nullptr, "dlopen of the native image");
    build_identity = symbol<build_identity_fn>(image, "cugeo_geometry_cudf_get_build_identity");
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    expect(build_identity(reinterpret_cast<uint8_t const*>(CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST), 64,
        &info, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS, "public contract handshake");
    context_create = symbol<context_create_fn>(image, "cugeo_geometry_cudf_context_create");
    context_release = symbol<context_release_fn>(image, "cugeo_geometry_cudf_context_release");
    staging_get = symbol<staging_get_fn>(image, "cugeo_geometry_cudf_pinned_host_staging_get");
    pool_size_set = symbol<pool_size_set_fn>(image, "cugeo_geometry_cudf_pinned_host_pool_size_set");
  }

  cugeo_geometry_cudf_status create(cugeo_geometry_cudf_context** output, cugeo_geometry_cudf_diagnostic* diagnostic) const {
    static constexpr char provider[] = CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER;
    static constexpr char profile[] = CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE;
    auto build = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
    auto build_diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    expect(build_identity(reinterpret_cast<uint8_t const*>(CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST), 64, &build, &build_diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS, "build identity");
    auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_desc);
    desc.device_ordinal = 0;
    desc.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE;
    desc.process_id = static_cast<std::uint64_t>(::getpid());
    desc.maximum_rows = 1024;
    desc.input_device_bytes = 32 * kMiB;
    desc.spatial_device_bytes = 128 * kMiB;
    desc.relational_device_bytes = 64 * kMiB;
    desc.export_device_bytes = 16 * kMiB;
    desc.composite_device_bytes = 240 * kMiB + 16;
    desc.spatial_provider = {reinterpret_cast<std::uint8_t const*>(provider),
                             sizeof(provider) - 1};
    desc.spatial_profile = {reinterpret_cast<std::uint8_t const*>(profile),
                            sizeof(profile) - 1};
    desc.spatial_qualification_digest =
        cugeo::geometry::cudf::test::build_record_identity(build, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE);
    desc.complete_backend_digest = build.complete_backend_digest;
    return context_create(&desc, output, diagnostic);
  }

  cugeo_geometry_cudf_pinned_host_staging_info staging() const {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_pinned_host_staging_info);
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    expect(staging_get(&info, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS, "pinned host staging info");
    return info;
  }
};

void environment_size_fails_context_creation() {
  auto const* size = std::getenv("LIBCUDF_PINNED_POOL_SIZE");
  auto const* max_size = std::getenv("LIBCUDF_PINNED_POOL_MAX_SIZE");
  expect(size != nullptr && std::strcmp(size, kEnvironmentSize) == 0 &&
             max_size != nullptr && std::strcmp(max_size, kEnvironmentSize) == 0,
         "mode env needs LIBCUDF_PINNED_POOL_SIZE and LIBCUDF_PINNED_POOL_MAX_SIZE at 2^60");
  Api const api;
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(api.pool_size_set(0, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS, "pool size request");
  for (std::uint64_t attempt = 1; attempt <= 2; ++attempt) {
    cugeo_geometry_cudf_context* context = reinterpret_cast<cugeo_geometry_cudf_context*>(std::uintptr_t{1});
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const status = api.create(&context, &diagnostic);
    std::printf("pinned_pool_reservation_test: env attempt %llu status %d: %s\n",
                static_cast<unsigned long long>(attempt), static_cast<int>(status),
                diagnostic.message);
    expect(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED && diagnostic.status == status &&
               context == nullptr,
           "a failed default pool reservation is not CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED");
    expect(std::strstr(diagnostic.message, "default pinned pool") != nullptr &&
               std::strstr(diagnostic.message, "LIBCUDF_PINNED_POOL_SIZE=") != nullptr,
           "the failure does not name libcudf's default pinned pool and its environment");
    auto const info = api.staging();
    expect(info.wrapped == 0 && info.default_pool_unreserved == 0 &&
               info.host_allocation_failures == attempt,
           "a failed default pool reservation was not counted once per creation");
  }
}

void configured_size_falls_back_without_a_pool() {
  expect(::unsetenv("LIBCUDF_PINNED_POOL_SIZE") == 0 &&
             ::unsetenv("LIBCUDF_PINNED_POOL_MAX_SIZE") == 0,
         "clear the pool environment");
  Api const api;
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(api.pool_size_set(std::uint64_t{1} << 60, &diagnostic) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
             diagnostic.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
         "a pool size whose 16x maximum overflows was accepted");
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(api.pool_size_set(kConfiguredSize, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS,
         "pool size request");
  cugeo_geometry_cudf_context* context{};
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = api.create(&context, &diagnostic);
  std::printf("pinned_pool_reservation_test: configured status %d: %s\n",
              static_cast<int>(status), diagnostic.message);
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS && context != nullptr,
         "context creation did not fall back to the pool-less default resource");
  auto const info = api.staging();
  expect(info.wrapped == 1 && info.default_pool_unreserved == 1 &&
             info.host_allocation_failures == 0,
         "the pool-less default resource is not the wrapped one");
  api.context_release(context);
}

void rejected_size_falls_back_without_a_pool() {
  auto const* size = std::getenv("LIBCUDF_PINNED_POOL_SIZE");
  auto const* max_size = std::getenv("LIBCUDF_PINNED_POOL_MAX_SIZE");
  expect(size == nullptr && max_size != nullptr && std::strcmp(max_size, "4096") == 0,
         "mode rejected needs only LIBCUDF_PINNED_POOL_MAX_SIZE=4096");
  Api const api;
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(api.pool_size_set(8192, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS, "pool size request");
  cugeo_geometry_cudf_context* context{};
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = api.create(&context, &diagnostic);
  std::printf("pinned_pool_reservation_test: rejected status %d: %s\n",
              static_cast<int>(status), diagnostic.message);
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS && context != nullptr,
         "a rejected pool size did not fall back to the pool-less default resource");
  auto const info = api.staging();
  expect(info.wrapped == 1 && info.default_pool_unreserved == 1 &&
             info.host_allocation_failures == 0,
         "the pool-less default resource is not the wrapped one");
  api.context_release(context);
}

void invalid_environment_fails_context_creation() {
  auto const* size = std::getenv("LIBCUDF_PINNED_POOL_SIZE");
  auto const* max_size = std::getenv("LIBCUDF_PINNED_POOL_MAX_SIZE");
  expect(size != nullptr && std::strcmp(size, "8192") == 0 && max_size != nullptr &&
             std::strcmp(max_size, "4096") == 0,
         "mode invalid-env needs LIBCUDF_PINNED_POOL_SIZE=8192, LIBCUDF_PINNED_POOL_MAX_SIZE=4096");
  Api const api;
  cugeo_geometry_cudf_context* context = reinterpret_cast<cugeo_geometry_cudf_context*>(std::uintptr_t{1});
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const status = api.create(&context, &diagnostic);
  std::printf("pinned_pool_reservation_test: invalid-env status %d: %s\n",
              static_cast<int>(status), diagnostic.message);
  expect(status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && context == nullptr &&
             std::strstr(diagnostic.message, "LIBCUDF_PINNED_POOL_MAX_SIZE") != nullptr,
         "rejected pool environment sizes are not CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT naming them");
  expect(api.staging().wrapped == 0, "a context creation that failed wrapped a resource");
}

void injected_construction_failure(bool fail_poolless) {
  expect(::unsetenv("LIBCUDF_PINNED_POOL_SIZE") == 0 &&
             ::unsetenv("LIBCUDF_PINNED_POOL_MAX_SIZE") == 0,
         "clear the pool environment");
  using cugeo::geometry::cuda::test_support::seam_symbol;
  auto const arm = seam_symbol<void (*)(int)>("pinned_pool_construction_arm");
  auto const disarm = seam_symbol<void (*)()>("pinned_pool_construction_disarm");
  auto const requested_fired =
      seam_symbol<int (*)()>("pinned_pool_construction_requested_fired");
  auto const poolless_fired =
      seam_symbol<int (*)()>("pinned_pool_construction_poolless_fired");
  Api const api;
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(api.pool_size_set(4096, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS, "small pool size request");
  for (int attempt = 0; attempt < (fail_poolless ? 2 : 1); ++attempt) {
    arm(fail_poolless);
    cugeo_geometry_cudf_context* context = reinterpret_cast<cugeo_geometry_cudf_context*>(std::uintptr_t{1});
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const status = api.create(&context, &diagnostic);
    std::printf("pinned_pool_reservation_test: construction attempt %d status %d\n",
                attempt + 1, static_cast<int>(status));
    expect(requested_fired() != 0, "no real construction allocation was refused");
    if (fail_poolless) {
      expect(status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED && diagnostic.status == status &&
                 context == nullptr,
             "construction exhaustion must report host allocation failure and clear output");
      expect(poolless_fired() != 0, "no pool-less construction allocation was refused");
    } else {
      expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS && diagnostic.status == status && context != nullptr,
             "a refused construction must retry with a pool-less resource");
      api.context_release(context);
    }
  }
  disarm();
  if (fail_poolless) {
    // A failed creation publishes no default resource; a later call can retry.
    cugeo_geometry_cudf_context* context{};
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    expect(api.create(&context, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS && context != nullptr,
           "context creation did not recover after construction exhaustion");
    api.context_release(context);
  }
  auto const info = api.staging();
  expect(info.wrapped == 1 && (fail_poolless || info.default_pool_unreserved == 1),
         "the recovered context did not wrap the expected default resource");
  cugeo_geometry_cudf_context* context{};
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(api.create(&context, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS && context != nullptr,
         "a subsequent context could not reuse the installed resource");
  api.context_release(context);
}

}

int main(int argc, char** argv) {
  expect(argc == 2,
         "usage: pinned_pool_reservation_test "
         "env|configured|rejected|invalid-env|construction-retry|construction-failure");
  if (std::strcmp(argv[1], "env") == 0) {
    environment_size_fails_context_creation();
  } else if (std::strcmp(argv[1], "configured") == 0) {
    configured_size_falls_back_without_a_pool();
  } else if (std::strcmp(argv[1], "rejected") == 0) {
    rejected_size_falls_back_without_a_pool();
  } else if (std::strcmp(argv[1], "invalid-env") == 0) {
    invalid_environment_fails_context_creation();
  } else if (std::strcmp(argv[1], "construction-retry") == 0) {
    injected_construction_failure(false);
  } else if (std::strcmp(argv[1], "construction-failure") == 0) {
    injected_construction_failure(true);
  } else {
    expect(false, "unknown mode");
  }
  std::printf("pinned_pool_reservation_test %s: ok\n", argv[1]);
  return 0;
}
