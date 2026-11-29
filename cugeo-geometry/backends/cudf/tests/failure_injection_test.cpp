// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "context_core.hpp"
#include "api_boundary.hpp"
#include "handles.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"
#include "support/failing_resource.hpp"

#include <cassert>
#include <cstddef>
#include <memory_resource>
#include <new>
#include <atomic>

namespace {

using cugeo::geometry::cudf::test::FailingResource;

}

int main() {
  using namespace cugeo::geometry::cudf::detail;
  bool succeeded = false;
  std::size_t successful_request_count = 0;
  for (std::size_t fail_at = 0; fail_at < 1024 && !succeeded; ++fail_at) {
    cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
    FailingResource resource(fail_at);
    cugeo_geometry_cudf_context* context = nullptr;
    cugeo_geometry_cudf_program* program = nullptr;
    cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto status = boundary(&diagnostic, [&] {
      context = create_test_context(fixture.backend, &resource);
      auto preflight = validate_program(*context, fixture.descriptor, &resource);
      program = copy_program(context, fixture.descriptor, preflight, &resource);
    });
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      succeeded = true;
      successful_request_count = resource.requests();
    } else {
      assert(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
      assert(diagnostic.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
      assert(program == nullptr);
    }
    if (program != nullptr) program->release();
    if (context != nullptr) {
      assert(context->reference_count_for_test() == 1);
      context->release();
    }
    assert(resource.outstanding() == 0);
  }
  assert(succeeded);
  // This rich path allocates the handle, context registry, validation maps and
  // sets, every owned descriptor array (including fields and references), and
  // the consolidated text arena.  The sequential fail-at sweep has therefore
  // injected failure at each one of these requests before the success pass.
  assert(successful_request_count > 20);

  struct CallbackState { std::atomic<unsigned> calls{}; } callback_state;
  auto callback = [](void* state) {
    static_cast<CallbackState*>(state)->calls.fetch_add(1, std::memory_order_relaxed);
  };
  for (std::size_t fail_at = 0; fail_at < 2; ++fail_at) {
    FailingResource resource(fail_at);
    cugeo_geometry_cudf_external_owner_desc descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
    descriptor.state = &callback_state;
    descriptor.release = callback;
    cugeo_geometry_cudf_external_owner* owner = nullptr;
    cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto status = boundary(&diagnostic, [&] {
      owner = create_external_owner(descriptor, &resource);
    });
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      owner->release();
      assert(callback_state.calls.load(std::memory_order_relaxed) == 1);
    } else {
      assert(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
      assert(owner == nullptr);
      assert(callback_state.calls.load(std::memory_order_relaxed) == 0);
    }
    assert(resource.outstanding() == 0);
  }

  // boundary() gives a thrown value that is no std::exception
  // CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, in the diagnostic too, instead of letting it
  // reach the C caller.
  cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(boundary(&diagnostic, [] { throw 7; }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(diagnostic.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
}
