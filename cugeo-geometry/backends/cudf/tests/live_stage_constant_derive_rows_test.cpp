// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "program_execution_schema.hpp"
#include "stage_program_builder.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_values.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory_resource>
#include <string>
#include <vector>

namespace stage = cugeo::geometry::cudf::detail::stage;
namespace sb = cugeo::geometry::cudf::test::stage_builder;

namespace {

constexpr char const* kSquare = "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))";

void check(bool condition, std::string const& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

// `rows` dense rows starting at `first`, as one chunk of the Read.
stage::Frame chunk(stage::Env& env, std::uint64_t first, ::cudf::size_type rows) {
  stage::Frame frame;
  frame.rows = rows;
  frame.row_ids = stage::dense_row_ids(env, first, rows);
  frame.dense_first = first;
  return frame;
}

// One execution of READ -> PROJECT ST_Buffer(kSquare, 1[, 'invalid']); runs
// `body` with the Env and the buffer's expression index.
template <typename Body>
void with_buffer(cugeo::geometry::cuda::context const& context, bool invalid_style, Body body) {
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource resource;
  sb::StageProgramBuilder builder;
  auto read = builder.read("points", "rows", {{1, "x", sb::float64(false)}});
  builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> arguments{builder.literal_geometry(kSquare),
                                       builder.literal(sb::float64(false), true,
                                                       sb::float_bits(1.0))};
  if (invalid_style) arguments.push_back(builder.literal_text("invalid"));
  auto const type = sb::geometry(sb::kRegionFamilies, false);
  auto const buffered =
      builder.call("spatial:buffer", invalid_style ? "geometry_float64_text" : "geometry_float64",
                   arguments, type);
  builder.result(builder.project(read, {buffered}, {{2, "g", type}}));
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
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &env.cuda_context,
                                                  &env.device_ordinal, &diagnostic),
                      diagnostic);
  body(env, expression);
  check(cudaStreamSynchronize(stream.value()) == cudaSuccess, "stream completes");
}

// The caller holds the column while it compares handles: a released handle's
// address can be reused by a later allocation.
stage::Column constant_geometry(stage::Env& env, std::size_t expression,
                                stage::Frame const& frame, std::string const& what) {
  auto value = stage::evaluate(env, expression, frame);
  check(value.kind == stage::Column::Kind::kGeometry && value.geometry.constant &&
            !value.geometry.null_constant && value.geometry.handle != nullptr,
        what + " is a non-NULL constant geometry");
  return value;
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

  // A closed Text option: no row, no error; the next chunk's row raises.
  with_buffer(context, true, [](stage::Env& env, std::size_t expression) {
    (void)stage::evaluate(env, expression, chunk(env, 0, 0));
    for (std::uint64_t first = 0; first < 2; ++first) {
      auto const at = "invalid style, chunk with a row at " + std::to_string(first) + ": ";
      try {
        (void)stage::evaluate(env, expression, chunk(env, first, 1));
      } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
        check(error.status() == CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE,
              at + "CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE, got " + std::to_string(error.status()));
        continue;
      }
      check(false, at + "raises");
    }
  });

  // A valid buffer: every chunk with rows holds one handle.
  with_buffer(context, false, [](stage::Env& env, std::size_t expression) {
    (void)stage::evaluate(env, expression, chunk(env, 0, 0));
    auto const first = constant_geometry(env, expression, chunk(env, 0, 1), "chunk 0");
    (void)stage::evaluate(env, expression, chunk(env, 1, 0));
    auto const second = constant_geometry(env, expression, chunk(env, 1, 2), "chunk 1");
    check(first.geometry.handle == second.geometry.handle,
          "chunks with rows hold one buffered constant");
  });

  CUcontext popped{};
  check(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == primary, "pop the CUDA context");
  std::cout << "live_stage_constant_derive_rows_test: ok\n";
  return 0;
}
