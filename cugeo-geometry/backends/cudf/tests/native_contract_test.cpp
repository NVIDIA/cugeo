// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/sdk_identity.hpp"

#include <cassert>
#include <array>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {

cugeo_geometry_cudf_diagnostic diagnostic() {
  cugeo_geometry_cudf_diagnostic result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  return result;
}

cugeo_geometry_cudf_digest256 qualification_digest() {
  return cugeo::geometry::cudf::test::spatial_qualification_digest();
}

cugeo_geometry_cudf_context_desc descriptor(cugeo_geometry_cudf_digest256 backend) {
  static constexpr char provider[] = CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER;
  static constexpr char profile[] = CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE;
  cugeo_geometry_cudf_context_desc result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_desc);
  result.device_ordinal = 0;
  result.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE;
  result.process_id = static_cast<std::uint64_t>(::getpid());
  result.maximum_rows = 1024;
  result.composite_device_bytes = 1;
  result.spatial_provider = {
      reinterpret_cast<std::uint8_t const*>(provider), sizeof(provider) - 1};
  result.spatial_profile = {
      reinterpret_cast<std::uint8_t const*>(profile), sizeof(profile) - 1};
  result.spatial_qualification_digest = qualification_digest();
  result.complete_backend_digest = backend;
  return result;
}

cugeo_geometry_cudf_status create(cugeo_geometry_cudf_context_desc const& value) {
  cugeo_geometry_cudf_context* context = reinterpret_cast<cugeo_geometry_cudf_context*>(1);
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_context_create(&value, &context, &diag);
  assert(context == nullptr);
  assert(diag.status == status);
  return status;
}

cugeo_geometry_cudf_status create_allow_native(cugeo_geometry_cudf_context_desc const& value) {
  cugeo_geometry_cudf_context* context = nullptr;
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_context_create(&value, &context, &diag);
  assert(diag.status == status);
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
    assert(context != nullptr);
    cugeo_geometry_cudf_context_release(context);
  } else {
    assert(context == nullptr);
  }
  return status;
}

}

int main() {
  cugeo_geometry_cudf_build_identity_info build = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
  auto diag = diagnostic();
  assert(cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &build, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto base = descriptor(build.complete_backend_digest);

  auto value = base;
  value.struct_size -= 1;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  value = base;
  value.struct_size += 1;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  value = base;
  value.reserved[2] = 1;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  value = base;
  value.device_ordinal = -1;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  value = base;
  value.process_id += 1;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  value = base;
  value.maximum_rows = 0;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  value = base;
  value.maximum_rows = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  value = base;
  value.composite_device_bytes = 0;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  value = base;
  value.input_device_bytes = 2;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  // Any nonzero input envelope enables the separate fixed 16-byte validation
  // obligation, which the shared composite budget must cover.
  value = base;
  value.input_device_bytes = 1;
  value.composite_device_bytes = 17;
  assert(create_allow_native(value) != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  value = base;
  value.input_device_bytes = 15;
  value.composite_device_bytes = 31;
  assert(create_allow_native(value) != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  // A device memory limit below the minimum is refused before any device work.
  for (auto const limit : {std::uint64_t{1}, std::uint64_t{CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES} - 1}) {
    value = base;
    value.device_memory_limit_bytes = limit;
    assert(create(value) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  value = base;
  value.pinned_host_policy = 99;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  value = base;
  value.pinned_host_bytes = 1;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  value = base;
  value.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  value = base;
  value.spatial_provider.size = CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES + 1;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  value = base;
  value.spatial_provider.data = nullptr;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  value = base;
  value.spatial_provider.size = 0;
  value.spatial_provider.data = nullptr;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  value = base;
  static constexpr std::uint8_t invalid_utf8[]{0xc0, 0x80};
  value.spatial_provider = {invalid_utf8, sizeof(invalid_utf8)};
  assert(create(value) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  value = base;
  static constexpr std::uint8_t wrong_provider[]{'c', 'u', 'd', 'a'};
  value.spatial_provider = {wrong_provider, sizeof(wrong_provider)};
  assert(create(value) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  value = base;
  value.spatial_qualification_digest = {};
  assert(create(value) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  value = base;
  value.spatial_profile.data = nullptr;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  value = base;
  value.spatial_profile.size = 0;
  value.spatial_profile.data = nullptr;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  value = base;
  value.spatial_profile = {invalid_utf8, sizeof(invalid_utf8)};
  assert(create(value) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  value = base;
  static constexpr std::uint8_t wrong_profile[]{'p', 'o', 's', 't', 'g', 'i', 's'};
  value.spatial_profile = {wrong_profile, sizeof(wrong_profile)};
  assert(create(value) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  value = base;
  value.complete_backend_digest = {};
  assert(create(value) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);

  // All callers racing the first process-authority lookup observe the same
  // immutable result. The wrong caller digest stops every thread before CUDA
  // context acquisition while still exercising SDK/image introspection once.
  {
    constexpr std::size_t count = 16;
    std::barrier gate(static_cast<std::ptrdiff_t>(count + 1));
    std::array<cugeo_geometry_cudf_status, count> statuses{};
    std::vector<std::jthread> threads;
    threads.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      threads.emplace_back([&, index] {
        auto concurrent = base;
        concurrent.spatial_qualification_digest.bytes[0] ^= 0xff;
        gate.arrive_and_wait();
        statuses[index] = create(concurrent);
      });
    }
    gate.arrive_and_wait();
    threads.clear();
    for (auto status : statuses) assert(status == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  }
  value = base;
  value.spatial_qualification_digest.bytes[0] ^= 0xff;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  value = base;
  value.complete_backend_digest.bytes[0] ^= 0xff;
  assert(create(value) == CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH);

  cugeo_geometry_cudf_context_info context_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_context_get_info(nullptr, &context_info, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(cugeo_geometry_cudf_context_order_cudf_producer(nullptr, 0, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  cugeo_geometry_cudf_program_info program_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_info);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_program_get_info(nullptr, &program_info, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
}
