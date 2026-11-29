// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_execution_schema.hpp"
#include "stage_program_builder.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_values.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>

#include <chrono>
#include <memory>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory_resource>
#include <string>

namespace stage = cugeo::geometry::cudf::detail::stage;
namespace sb = cugeo::geometry::cudf::test::stage_builder;

namespace {

void check(bool condition, std::string const& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

stage::Frame chunk(stage::Env& env, std::uint64_t first, ::cudf::size_type rows) {
  stage::Frame frame;
  frame.rows = rows;
  frame.row_ids = stage::dense_row_ids(env, first, rows);
  frame.dense_first = first;
  return frame;
}

}

int main() {
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.owned_device_bytes = std::uint64_t{64} << 20;
  options.host_output_bytes = std::uint64_t{1} << 20;
  options.output_rows = 1024;
  options.point_tile = 128;
  options.work_per_launch = 128;
  auto context = cugeo::geometry::cuda::create_context(options);
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CUcontext primary{};
  std::int32_t ordinal{-1};
  cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &primary, &ordinal, &diagnostic),
                      diagnostic);
  check(cuCtxPushCurrent(primary) == CUDA_SUCCESS, "push the SDK's CUDA context");
  {
    rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
    rmm::mr::cuda_memory_resource resource;
    sb::StageProgramBuilder builder;
    auto read = builder.read("points", "rows", {{1, "x", sb::float64(false)}});
    builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const type = sb::binary(false);
    auto const written = builder.call("spatial:as_binary", "geometry",
                                      {builder.literal_geometry("POINT(1 2)")}, type);
    builder.result(builder.project(read, {written}, {{2, "wkb", type}}));
    auto const& program = builder.finish();
    stage::StagePlan plan{program};
    std::size_t expression = stage::kNone;
    for (auto const& relation : plan.relations()) {
      if (relation.kind == stage::RelKind::kProject) expression = plan.items()[relation.first_item];
    }
    check(expression != stage::kNone, "the program has a Project");
    cugeo::geometry::cudf::detail::ProgramExecutionSchema schema{std::pmr::new_delete_resource(), program};
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
    stage::Env env{plan, schema, stream, rmm::device_async_resource_ref{resource}, {},
                   cugeo::geometry::cudf::detail::RetainedLeases{
                       cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}};
#pragma GCC diagnostic pop
    env.spatial = context.get();
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &env.cuda_context,
                                                    &env.device_ordinal, &diagnostic),
                        diagnostic);
    auto& retained = *env.retained_exports;

    (void)stage::evaluate(env, expression, chunk(env, 0, 2));
    check(retained.pending() == 1, "the copy retains its export");
    check(cudaStreamSynchronize(stream.value()) == cudaSuccess, "the copy completes");
    env.spatial_call("next provider call");
    check(retained.pending() == 0, "the next provider call releases a completed copy's export");

    // A provider call polls: behind a held stream it keeps the owner and
    // returns without waiting for the stream.
    cugeo::geometry::cuda::test_support::StreamGate closed(std::chrono::seconds(5));
    check(closed.hold(stream.value()) == cudaSuccess, "hold the stream");
    check(closed.wait_entered(), "the stream reaches the gate");
    auto owner = std::make_shared<int>(0);
    std::weak_ptr<const void> watched = owner;
    retained.retain(::cuda::stream_ref{stream.value()}, std::move(owner));
    env.spatial_call("next provider call");
    check(closed.held() && !watched.expired() && retained.pending() == 1,
          "a provider call keeps, without waiting, what the held stream still reads");
    closed.open();
    check(cudaStreamSynchronize(stream.value()) == cudaSuccess, "the stream passes the gate");
    check(!closed.expired(), "the gate held until the test opened it");
    env.spatial_call("next provider call");
    check(watched.expired() && retained.pending() == 0,
          "the owner is released once the stream passed it");
  }
  CUcontext popped{};
  check(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == primary, "pop the CUDA context");
  std::cout << "live_stage_retained_exports_test: ok\n";
  return 0;
}
