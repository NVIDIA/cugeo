// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "sdk_identity.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace cugeo::geometry::cudf::test {

// A context's row envelope, device budgets and allocators.
// `composite_device_bytes` zero is the sum of the four category budgets plus
// 16. `pinned_host_bytes` nonzero is a process-envelope accounting budget
// (CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE); zero pins nothing
// (CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE). A null allocator selects the process pool.
struct NativeContextResources {
  std::uint64_t maximum_rows{10'000'000};
  std::uint64_t input_device_bytes{std::uint64_t{256} << 20};
  std::uint64_t spatial_device_bytes{std::uint64_t{64} << 20};
  std::uint64_t relational_device_bytes{};
  std::uint64_t export_device_bytes{};
  std::uint64_t composite_device_bytes{};
  std::uint64_t device_memory_limit_bytes{};
  std::uint64_t pinned_host_bytes{};
  cugeo_geometry_cudf_allocator const* device_allocator{};
  cugeo_geometry_cudf_allocator const* host_allocator{};
  // cugeo_geometry_cudf_context_desc.crs_definitions; absent leaves ST_Transform not
  // executable.
  cugeo_geometry_cudf_crs_definition const* crs_definitions{};
  std::uint64_t crs_definition_count{};
};

// cugeo_geometry_cudf_context_create of a context on device 0 for the running build with
// the native provider and profile, writing the context to `output` and the
// build's complete backend digest to `backend` when not null. The caller
// owns the context.
inline cugeo_geometry_cudf_status try_create_native_context(NativeContextResources const& resources,
                                              cugeo_geometry_cudf_context** output, cugeo_geometry_cudf_diagnostic* diag,
                                              cugeo_geometry_cudf_digest256* backend = nullptr) {
  auto const build = build_identity();
  static constexpr char provider[] = CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER;
  static constexpr char profile[] = CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE;
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_desc);
  desc.device_ordinal = 0;
  desc.pinned_host_policy = resources.pinned_host_bytes == 0 ? CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE
                                                             : CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE;
  desc.pinned_host_bytes = resources.pinned_host_bytes;
  desc.process_id = static_cast<std::uint64_t>(::getpid());
  desc.maximum_rows = resources.maximum_rows;
  desc.input_device_bytes = resources.input_device_bytes;
  desc.spatial_device_bytes = resources.spatial_device_bytes;
  desc.relational_device_bytes = resources.relational_device_bytes;
  desc.export_device_bytes = resources.export_device_bytes;
  desc.composite_device_bytes =
      resources.composite_device_bytes != 0
          ? resources.composite_device_bytes
          : resources.input_device_bytes + resources.spatial_device_bytes +
                resources.relational_device_bytes + resources.export_device_bytes + 16;
  desc.device_memory_limit_bytes = resources.device_memory_limit_bytes;
  desc.device_allocator = resources.device_allocator;
  desc.host_allocator = resources.host_allocator;
  desc.crs_definitions = resources.crs_definitions;
  desc.crs_definition_count = resources.crs_definition_count;
  desc.spatial_provider = {reinterpret_cast<std::uint8_t const*>(provider), sizeof(provider) - 1};
  desc.spatial_profile = {reinterpret_cast<std::uint8_t const*>(profile), sizeof(profile) - 1};
  desc.spatial_qualification_digest = build_record_identity(build, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE);
  desc.complete_backend_digest = build.complete_backend_digest;
  if (backend != nullptr) *backend = build.complete_backend_digest;
  return cugeo_geometry_cudf_context_create(&desc, output, diag);
}

// try_create_native_context's context. Aborts the test, printing the status
// and diagnostic, when the context cannot be created.
inline cugeo_geometry_cudf_context* create_native_context(NativeContextResources const& resources,
                                            cugeo_geometry_cudf_digest256* backend = nullptr) {
  cugeo_geometry_cudf_context* value{};
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  if (auto const status = try_create_native_context(resources, &value, &diag, backend);
      status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::fprintf(stderr, "context create: status %d: %s\n", static_cast<int>(status),
                 diag.message);
    std::abort();
  }
  return value;
}

// Owns one context from create_native_context and releases it on
// destruction.
class NativeContext {
 public:
  explicit NativeContext(NativeContextResources const& resources = {})
      : value{create_native_context(resources, &backend)} {}
  NativeContext(NativeContext const&) = delete;
  NativeContext& operator=(NativeContext const&) = delete;
  ~NativeContext() { cugeo_geometry_cudf_context_release(value); }

  // The build's complete backend digest the context was created for.
  cugeo_geometry_cudf_digest256 backend{};
  cugeo_geometry_cudf_context* value{};
};

}
