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
#include <vector>

namespace stage = cugeo::geometry::cudf::detail::stage;
namespace sb = cugeo::geometry::cudf::test::stage_builder;

namespace {

void check(bool condition, char const* what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

cugeo::geometry::cuda::geometry upload_point(cugeo::geometry::cuda::context const& context, double x, double y,
                                    std::uint64_t identity) {
  double coordinates[4]{x, y, 0, 0};
  std::uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
  std::uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY;
  auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  d.kind = CUGEO_GEOMETRY_CUDA_POINT;
  d.rows = d.vertices = 1;
  d.coordinate_stride_bytes = 32;
  d.coordinates_bytes = sizeof(coordinates);
  d.states_bytes = d.dimensions_bytes = 1;
  d.coordinates = coordinates;
  d.states = &state;
  d.dimensions = &dimension;
  d.identity.hi = d.identity.assurance_hi = identity;
  d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  d.identity.srid = 4326;
  return cugeo::geometry::cuda::upload(context, d);
}

// One row whose only column is the constant row 0 of `handle`.
stage::Frame constant_part(stage::Env& env, cugeo_geometry_cuda_geometry* handle, std::uint64_t first) {
  stage::Frame frame;
  frame.rows = 1;
  frame.row_ids = stage::dense_row_ids(env, first, 1);
  frame.dense_first = first;
  stage::Column column;
  column.kind = stage::Column::Kind::kGeometry;
  column.geometry.handle = handle;
  column.geometry.rows = 1;
  column.geometry.kind = CUGEO_GEOMETRY_CUDA_POINT;
  column.geometry.family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
  column.geometry.constant = true;
  column.geometry.constant_row = 0;
  frame.columns.push_back(column);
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
    builder.result(read);
    auto const& program = builder.finish();
    stage::StagePlan plan{program};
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
    auto a = upload_point(context, 1.0, 2.0, 0x2230'0001);
    auto b = upload_point(context, 3.0, 4.0, 0x2230'0002);

    // Chunks that hold one constant: the merged column is that constant.
    auto const kept = stage::concatenate(
        env, {constant_part(env, a.get(), 0), constant_part(env, a.get(), 1)},
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
    check(kept.rows == 2, "the merged relation holds both chunks' rows");
    auto const& geometry = kept.columns.at(0).geometry;
    check(geometry.constant && !geometry.null_constant && geometry.handle == a.get() &&
              geometry.constant_row == 0,
          "chunks holding one constant keep it");

    // Chunks whose constants differ: refused, never merged.
    try {
      (void)stage::concatenate(
          env, {constant_part(env, a.get(), 0), constant_part(env, b.get(), 1)},
          CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
      check(false, "chunks whose constants differ are refused");
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      check(error.status() == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            "chunks whose constants differ are CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE");
    }
    check(cudaStreamSynchronize(stream.value()) == cudaSuccess, "stream completes");
  }
  CUcontext popped{};
  check(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == primary, "pop the CUDA context");
  std::cout << "live_stage_constant_merge_test: ok\n";
  return 0;
}
