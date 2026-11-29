// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/arrow_c_abi.h"
#include "cugeo/geometry/cudf/native_authority.h"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using context_create_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_context_desc const*, cugeo_geometry_cudf_context**,
                                           cugeo_geometry_cudf_diagnostic*);
using context_get_info_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_context_info*,
                                             cugeo_geometry_cudf_diagnostic*);
using context_ref_fn = void (*)(cugeo_geometry_cudf_context*);
using program_get_info_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_program*, cugeo_geometry_cudf_program_info*,
                                             cugeo_geometry_cudf_diagnostic*);
using program_ref_fn = void (*)(cugeo_geometry_cudf_program*);
using result_get_info_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_result*, cugeo_geometry_cudf_result_info*,
                                            cugeo_geometry_cudf_diagnostic*);
using result_ref_fn = void (*)(cugeo_geometry_cudf_result*);
using result_arrow_fn = cugeo_geometry_cudf_status (*)(cugeo_geometry_cudf_result*, cugeo_geometry_cudf_cuda_consumer const*,
                                         cugeo_geometry_cudf_arrow_export_options const*, ArrowSchema*,
                                         ArrowDeviceArray*, cugeo_geometry_cudf_diagnostic*);

struct Api {
  void* image{};
  context_create_fn context_create{};
  context_get_info_fn context_get_info{};
  context_ref_fn context_retain{};
  context_ref_fn context_release{};
  program_get_info_fn program_get_info{};
  program_ref_fn program_retain{};
  program_ref_fn program_release{};
  result_get_info_fn result_get_info{};
  result_ref_fn result_retain{};
  result_ref_fn result_release{};
  result_arrow_fn result_arrow{};
};

template <class Function>
Function symbol(void* image, char const* name) {
  auto* address = ::dlsym(image, name);
  assert(address != nullptr);
  return reinterpret_cast<Function>(address);
}

Api load() {
  Api result{};
  result.image = ::dlopen(TEST_LIBRARY_PATH, RTLD_NOW | RTLD_LOCAL);
  assert(result.image != nullptr);
  auto get_identity = symbol<decltype(&cugeo_geometry_cudf_get_build_identity)>(result.image, "cugeo_geometry_cudf_get_build_identity");
  auto identity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(get_identity(reinterpret_cast<uint8_t const*>(CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST), 64,
      &identity, &diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  result.context_create = symbol<context_create_fn>(result.image, "cugeo_geometry_cudf_context_create");
  result.context_get_info =
      symbol<context_get_info_fn>(result.image, "cugeo_geometry_cudf_context_get_info");
  result.context_retain = symbol<context_ref_fn>(result.image, "cugeo_geometry_cudf_context_retain");
  result.context_release = symbol<context_ref_fn>(result.image, "cugeo_geometry_cudf_context_release");
  result.program_get_info =
      symbol<program_get_info_fn>(result.image, "cugeo_geometry_cudf_program_get_info");
  result.program_retain = symbol<program_ref_fn>(result.image, "cugeo_geometry_cudf_program_retain");
  result.program_release = symbol<program_ref_fn>(result.image, "cugeo_geometry_cudf_program_release");
  result.result_get_info =
      symbol<result_get_info_fn>(result.image, "cugeo_geometry_cudf_result_get_info");
  result.result_retain = symbol<result_ref_fn>(result.image, "cugeo_geometry_cudf_result_retain");
  result.result_release = symbol<result_ref_fn>(result.image, "cugeo_geometry_cudf_result_release");
  result.result_arrow = symbol<result_arrow_fn>(
      result.image, "cugeo_geometry_cudf_result_export_arrow_device");
  return result;
}

cugeo_geometry_cudf_diagnostic diagnostic() {
  return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
}

cugeo_geometry_cudf_context_desc descriptor() {
  static constexpr char provider[] = CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER;
  static constexpr char profile[] = CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE;
  cugeo_geometry_cudf_context_desc result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_desc);
  result.device_ordinal = 0;
  result.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE;
  result.process_id = static_cast<std::uint64_t>(::getpid());
  result.maximum_rows = 1;
  result.composite_device_bytes = 1;
  result.spatial_provider = {
      reinterpret_cast<std::uint8_t const*>(provider), sizeof(provider) - 1};
  result.spatial_profile = {
      reinterpret_cast<std::uint8_t const*>(profile), sizeof(profile) - 1};
  // Nonzero but deliberately incorrect. A child-local image reaches the
  // authority comparison and rejects this value without initializing CUDA.
  result.spatial_qualification_digest.bytes[0] = 1;
  result.complete_backend_digest.bytes[0] = 1;
  return result;
}

int wait_for(pid_t child) {
  int status = 0;
  assert(::waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status));
  return WEXITSTATUS(status);
}

void child_first_load() {
  auto child = ::fork();
  assert(child >= 0);
  if (child == 0) {
    auto api = load();
    auto desc = descriptor();
    cugeo_geometry_cudf_context* output = reinterpret_cast<cugeo_geometry_cudf_context*>(std::uintptr_t{1});
    auto diag = diagnostic();
    auto status = api.context_create(&desc, &output, &diag);
    _exit(status == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH && output == nullptr &&
                  diag.status == status
              ? 0
              : 1);
  }
  assert(wait_for(child) == 0);
}

void inherited_image_rejects_before_handle_access() {
  auto api = load();
  auto child = ::fork();
  assert(child >= 0);
  if (child == 0) {
    auto desc = descriptor();
    cugeo_geometry_cudf_context* output = reinterpret_cast<cugeo_geometry_cudf_context*>(std::uintptr_t{1});
    auto diag = diagnostic();
    if (api.context_create(&desc, &output, &diag) != CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH ||
        output != nullptr) {
      _exit(1);
    }

    // Poison values prove that the inherited-image check short-circuits before
    // dereferencing caller handles. Retain/release are specified as no-ops here.
    auto* poison_context = reinterpret_cast<cugeo_geometry_cudf_context*>(std::uintptr_t{1});
    api.context_retain(poison_context);
    api.context_release(poison_context);
    cugeo_geometry_cudf_context_info context_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
    diag = diagnostic();
    if (api.context_get_info(poison_context, &context_info, &diag) !=
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) {
      _exit(2);
    }

    auto* poison_program = reinterpret_cast<cugeo_geometry_cudf_program*>(std::uintptr_t{1});
    api.program_retain(poison_program);
    api.program_release(poison_program);
    cugeo_geometry_cudf_program_info program_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_info);
    diag = diagnostic();
    if (api.program_get_info(poison_program, &program_info, &diag) !=
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) {
      _exit(3);
    }

    auto* poison_result = reinterpret_cast<cugeo_geometry_cudf_result*>(std::uintptr_t{1});
    api.result_retain(poison_result);
    api.result_release(poison_result);
    cugeo_geometry_cudf_result_info result_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_result_info);
    diag = diagnostic();
    if (api.result_get_info(poison_result, &result_info, &diag) !=
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) {
      _exit(4);
    }
    cugeo_geometry_cudf_cuda_consumer consumer = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_consumer);
    ArrowSchema schema{};
    ArrowDeviceArray device{};
    schema.release = reinterpret_cast<void (*)(ArrowSchema*)>(1);
    device.array.release = reinterpret_cast<void (*)(ArrowArray*)>(1);
    diag = diagnostic();
    if (api.result_arrow(poison_result, &consumer, nullptr, &schema, &device, &diag) !=
          CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH || schema.release != nullptr ||
        device.array.release != nullptr) {
      _exit(5);
    }
    _exit(0);
  }
  assert(wait_for(child) == 0);
}

}

int main() {
  // Keep this order: the parent must not load the DSO before the first fork.
  child_first_load();
  inherited_image_rejects_before_handle_access();
}
