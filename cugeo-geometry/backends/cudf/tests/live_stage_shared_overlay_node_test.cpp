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

#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <memory_resource>
#include <string>
#include <vector>

namespace stage = cugeo::geometry::cudf::detail::stage;
namespace sb = cugeo::geometry::cudf::test::stage_builder;

namespace {

constexpr char const* kBand = "POLYGON((1 1, 9 1, 9 2.5, 1 2.5, 1 1))";
constexpr char const* kCrossing = "POLYGON((4 0, 6 0, 6 4, 4 4, 4 0))";
constexpr char const* kTouching = "POLYGON((1 2.5, 9 2.5, 9 4, 1 4, 1 2.5))";

void check(bool condition, std::string const& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

std::uint64_t area(sb::StageProgramBuilder& b, std::uint64_t g) {
  return b.call("spatial:area", "geometry", {g}, sb::float64(sb::any_nullable(b, {g})));
}

std::uint64_t intersection(sb::StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  constexpr std::uint32_t kAll = (CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION << 1) - 1;
  return b.call("spatial:intersection", "geometry_geometry", {l, r},
                sb::geometry(kAll, sb::any_nullable(b, {l, r})));
}

// The Project's items: area(I), I, for the crossing pair then the touching
// pair, where each area reads the projected node I itself.
struct Items final {
  std::size_t cross_area;
  std::size_t cross;
  std::size_t touch_area;
  std::size_t touch;
};

Items project_items(stage::StagePlan const& plan) {
  for (auto const& relation : plan.relations()) {
    if (relation.kind != stage::RelKind::kProject) continue;
    check(relation.item_count == 4, "the Project has four items");
    auto const items = plan.items().subspan(relation.first_item, relation.item_count);
    Items found{items[0], items[1], items[2], items[3]};
    auto const& expressions = plan.expressions();
    check(plan.call_arguments(expressions[found.cross_area])[0] == found.cross &&
              plan.call_arguments(expressions[found.touch_area])[0] == found.touch,
          "each area reads the projected intersection node");
    return found;
  }
  check(false, "the program has a Project");
  return {};
}

// One dense row starting at `first`, as one chunk of the Read.
stage::Frame chunk(stage::Env& env, std::uint64_t first) {
  stage::Frame frame;
  frame.rows = 1;
  frame.row_ids = stage::dense_row_ids(env, first, 1);
  frame.dense_first = first;
  return frame;
}

double float_value(stage::Env& env, stage::Column const& column, std::string const& what) {
  if (column.kind == stage::Column::Kind::kScalar) {
    auto const& scalar = dynamic_cast<::cudf::numeric_scalar<double> const&>(*column.scalar);
    check(scalar.is_valid(env.stream), what + " is not NULL");
    return scalar.value(env.stream);
  }
  check(column.kind == stage::Column::Kind::kValue && column.lazy == nullptr &&
            column.view.size() == 1,
        what + " is one value");
  auto const element = ::cudf::get_element(column.view, 0, env.stream, env.mr);
  auto const& scalar = static_cast<::cudf::numeric_scalar<double> const&>(*element);
  check(scalar.is_valid(env.stream), what + " is not NULL");
  return scalar.value(env.stream);
}

void check_area(stage::Env& env, std::size_t expression, double expected,
                stage::Frame const& frame, std::string const& what) {
  auto const value = float_value(env, stage::evaluate(env, expression, frame), what);
  check(std::abs(value - expected) <= 1e-12,
        what + " is " + std::to_string(expected) + ", got " + std::to_string(value));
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

// Two chunks of one execution; `area_first` reads each pair's area before
// its geometry, else after.
void run(cugeo::geometry::cuda::context const& context, bool area_first) {
  auto const order = std::string{area_first ? "area first" : "geometry first"};
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource resource;
  sb::StageProgramBuilder builder;
  auto read = builder.read("points", "rows", {{1, "x", sb::float64(false)}});
  builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const band = builder.literal_geometry(kBand);
  auto const cross = intersection(builder, band, builder.literal_geometry(kCrossing));
  auto const touch = intersection(builder, band, builder.literal_geometry(kTouching));
  auto const cross_area = area(builder, cross);
  auto const touch_area = area(builder, touch);
  auto project = builder.project(read, {cross_area, cross, touch_area, touch},
                                 {{2, "cross_area", builder.occurrence_type(cross_area)},
                                  {3, "cross", builder.occurrence_type(cross)},
                                  {4, "touch_area", builder.occurrence_type(touch_area)},
                                  {5, "touch", builder.occurrence_type(touch)}});
  builder.result(project);
  auto const& program = builder.finish();
  stage::StagePlan plan{program};
  auto const items = project_items(plan);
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

  std::optional<stage::Column> chunk0_cross, chunk0_touch;
  for (std::uint64_t first = 0; first < 2; ++first) {
    auto const frame = chunk(env, first);
    auto const at = order + ", chunk " + std::to_string(first) + ": ";
    auto const read_areas = [&] {
      check_area(env, items.cross_area, 3.0, frame, at + "the crossing pair's area");
      check_area(env, items.touch_area, 0.0, frame, at + "the touching pair's area");
    };
    if (area_first) read_areas();
    auto const cross = constant_geometry(env, items.cross, frame, at + "the crossing geometry");
    if (first == 0) chunk0_cross = cross;
    check(cross.geometry.handle == chunk0_cross->geometry.handle,
          at + "the crossing geometry is chunk 0's handle");
    auto const touch = constant_geometry(env, items.touch, frame, at + "the touching geometry");
    if (first == 0) chunk0_touch = touch;
    check(touch.geometry.handle == chunk0_touch->geometry.handle &&
              touch.geometry.kind == CUGEO_GEOMETRY_CUDA_WKB,
          at + "the touching geometry is chunk 0's WKB handle");
    if (!area_first) read_areas();
  }
  check(cudaStreamSynchronize(stream.value()) == cudaSuccess, order + ": stream completes");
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
  run(context, true);
  run(context, false);
  CUcontext popped{};
  check(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == primary, "pop the CUDA context");
  std::cout << "live_stage_shared_overlay_node_test: ok\n";
  return 0;
}
