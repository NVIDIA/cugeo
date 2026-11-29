// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/helmert.hpp>

#include <cassert>
#include <memory>

extern "C" uint32_t cugeo_proj_abi_version(void) {
  return CUGEO_PROJ_ABI_VERSION;
}

namespace {
int prepared_releases = 0;
int workspace_releases = 0;
int execution_releases = 0;
int waits = 0;
bool fail_execution_release = false;
}  // namespace

extern "C" cugeo_proj_error_code cugeo_proj_helmert_plan_from_profile_v1(
    const cugeo_proj_helmert_profile_options_v1*, cugeo_proj_helmert_plan_v1* out,
    cugeo_proj_error*) {
  *out = {};
  out->argument_layout_version = CUGEO_PROJ_HELMERT_ARGUMENT_LAYOUT_VERSION;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_prepare_cuda_v1(
    const cugeo_proj_helmert_plan_v1*, uintptr_t,
    cugeo_proj_helmert_prepared_v1** out, cugeo_proj_error*) {
  *out = reinterpret_cast<cugeo_proj_helmert_prepared_v1*>(0x1);
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_helmert_prepared_release_v1(
    cugeo_proj_helmert_prepared_v1*) {
  ++prepared_releases;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_workspace_create_v1(
    const cugeo_proj_helmert_prepared_v1*, cugeo_proj_helmert_workspace_v1** out,
    cugeo_proj_error*) {
  *out = reinterpret_cast<cugeo_proj_helmert_workspace_v1*>(0x2);
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_workspace_release_v1(
    cugeo_proj_helmert_workspace_v1*, cugeo_proj_error*) {
  ++workspace_releases;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_enqueue_prepared_v1(
    const cugeo_proj_helmert_prepared_v1*, cugeo_proj_helmert_workspace_v1* workspace,
    const cugeo_proj_helmert_io_v1*, uintptr_t, uint32_t,
    cugeo_proj_helmert_execution_v1** execution, cugeo_proj_error*) {
  *execution = workspace;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_execution_query_v1(
    cugeo_proj_helmert_execution_v1*, int* complete, cugeo_proj_error*) {
  *complete = 1;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_execution_wait_v1(
    cugeo_proj_helmert_execution_v1*, cugeo_proj_error*) {
  ++waits;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_execution_release_v1(
    cugeo_proj_helmert_execution_v1*, cugeo_proj_error* error) {
  ++execution_releases;
  if (fail_execution_release) {
    error->code = CUGEO_PROJ_CUDA_ERROR;
    return CUGEO_PROJ_CUDA_ERROR;
  }
  return CUGEO_PROJ_SUCCESS;
}

int main() {
  std::weak_ptr<int> retained;
  {
    const auto plan = cugeo::proj::helmert_plan::from_profile(
        cugeo::proj::helmert_profile::qnd95_to_wgs84);
    auto prepared = plan.prepare(cugeo::proj::cuda_context_ref(9));
    auto workspace = prepared.make_workspace();
    auto owner = std::make_shared<int>(7);
    retained = owner;
    cugeo::proj::resource_lease lease;
    lease.retain(owner);
    owner.reset();
    auto execution = prepared.enqueue(
        workspace, {}, cugeo::proj::cuda_stream_ref(4), std::move(lease));
    assert(!retained.expired());
    assert(execution.query());
    fail_execution_release = true;
    try {
      execution.wait();
      assert(false);
    } catch (const cugeo::proj::error&) {
    }
    assert(!retained.expired());
    fail_execution_release = false;
    execution.close();
    assert(retained.expired());
    assert(waits == 1);
    assert(execution_releases == 2);
  }
  assert(workspace_releases == 1);
  assert(prepared_releases == 1);

  std::weak_ptr<int> abandoned_owner;
  {
    const auto plan = cugeo::proj::helmert_plan::from_profile(
        cugeo::proj::helmert_profile::qnd95_to_wgs84);
    auto prepared = plan.prepare(cugeo::proj::cuda_context_ref(9));
    auto workspace = prepared.make_workspace();
    auto owner = std::make_shared<int>(8);
    abandoned_owner = owner;
    cugeo::proj::resource_lease lease;
    lease.retain(owner);
    owner.reset();
    auto execution = prepared.enqueue(
        workspace, {}, cugeo::proj::cuda_stream_ref(4), std::move(lease));
    fail_execution_release = true;
  }
  assert(!abandoned_owner.expired());
  assert(execution_releases == 3);
  assert(workspace_releases == 1);
  assert(prepared_releases == 1);
  return 0;
}
