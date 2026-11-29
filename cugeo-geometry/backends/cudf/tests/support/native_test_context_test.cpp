// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cudf::test::NativeContext and create_native_context
// (native_test_context.hpp): the context is on device 0 of this process for
// the running build, with each resource of NativeContextResources; a zero
// composite budget is the four category budgets plus 16; nonzero pinned host
// bytes select the process envelope and zero selects none; `backend` is the
// build's complete backend digest; a refused create aborts, checked in a
// re-run of the test executable.
#include "native_test_context.hpp"
#include "self_test.hpp"

#include <cstdlib>
#include <cstring>

namespace cugeo::geometry::cudf::test {
namespace {

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;

bool same(cugeo_geometry_cudf_digest256 const& left, cugeo_geometry_cudf_digest256 const& right)
{
  return std::memcmp(left.bytes, right.bytes, sizeof(left.bytes)) == 0;
}

cugeo_geometry_cudf_context_info info_of(NativeContext const& context)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  expect(cugeo_geometry_cudf_context_get_info(context.value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "context info");
  return info;
}

void holds_derived_budgets()
{
  NativeContextResources const resources{.maximum_rows = 1024,
                                         .input_device_bytes = 8 * kMiB,
                                         .spatial_device_bytes = 16 * kMiB,
                                         .relational_device_bytes = 2 * kMiB,
                                         .export_device_bytes = kMiB};
  NativeContext const context{resources};
  expect(context.value != nullptr, "a context is created");
  auto const info = info_of(context);
  expect(info.device_ordinal == 0, "device 0");
  expect(info.process_id == static_cast<std::uint64_t>(::getpid()), "this process");
  expect(info.maximum_rows == 1024, "maximum_rows");
  expect(info.input_device_bytes == 8 * kMiB && info.spatial_device_bytes == 16 * kMiB &&
             info.relational_device_bytes == 2 * kMiB && info.export_device_bytes == kMiB,
         "category budgets");
  expect(info.composite_device_bytes == 27 * kMiB + 16,
         "a zero composite budget is the category budgets plus 16");
  expect(info.pinned_host_policy == CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE && info.pinned_host_bytes == 0,
         "zero pinned host bytes pin nothing");
  expect(info.device_memory_limit_bytes == 0, "no device memory limit");
  auto const build = build_identity();
  expect(same(context.backend, build.complete_backend_digest) &&
             same(info.complete_backend_digest, build.complete_backend_digest),
         "backend is the build's complete backend digest");
  expect(same(info.spatial_qualification_digest,
              build_record_identity(build, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE)),
         "the running build's spatial profile");
}

void holds_given_budgets()
{
  NativeContextResources const resources{.maximum_rows = 4096,
                                         .composite_device_bytes = 512 * kMiB,
                                         .device_memory_limit_bytes = 1024 * kMiB,
                                         .pinned_host_bytes = 64 * kMiB};
  NativeContext const context{resources};
  auto const info = info_of(context);
  expect(info.maximum_rows == 4096, "maximum_rows");
  expect(info.input_device_bytes == 256 * kMiB && info.spatial_device_bytes == 64 * kMiB,
         "default category budgets");
  expect(info.composite_device_bytes == 512 * kMiB, "a nonzero composite budget is kept");
  expect(info.device_memory_limit_bytes == 1024 * kMiB, "device memory limit");
  expect(info.pinned_host_policy == CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE &&
             info.pinned_host_bytes == 64 * kMiB,
         "nonzero pinned host bytes are a process envelope");
}

}

void native_test_context_self_test()
{
  if (rerun_for("refused-native-context")) {
    NativeContext const refused{{.maximum_rows = 0}};
    std::_Exit(0);
  }
  holds_derived_budgets();
  holds_given_budgets();
  aborts_when_rerun("refused-native-context", "a refused context create aborts");
}

}
