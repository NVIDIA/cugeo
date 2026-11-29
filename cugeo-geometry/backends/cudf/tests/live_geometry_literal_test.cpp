// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Live WKT geometry literal materialization: a Point and a Polygon literal
// are materialized through the expression-program path, then evaluated by
// cugeo-geometry-cuda against uploaded geometry to prove the materialized values.
#include "api_boundary.hpp"
#include "geometry_literal_contract.hpp"
#include "geometry_literal_materialization.hpp"
#include "program_fixtures.hpp"

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda.h>

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory_resource>
#include <string>

using namespace cugeo::geometry::cudf::detail;

namespace {

void driver(CUresult status) { assert(status == CUDA_SUCCESS); }

cugeo_geometry_cuda_context_options context_options()
{
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.owned_device_bytes = std::uint64_t{512} * 1024 * 1024;

  options.host_output_bytes = 1024 * 1024;
  options.output_rows = 1024;
  options.point_tile = 128;
  options.work_per_launch = 128;
  return options;
}

class CurrentContext final {
 public:
  explicit CurrentContext(CUcontext context) : expected_(context)
  {
    driver(cuCtxPushCurrent(context));
  }
  CurrentContext(CurrentContext const&) = delete;
  CurrentContext& operator=(CurrentContext const&) = delete;
  ~CurrentContext()
  {
    CUcontext popped{};
    driver(cuCtxPopCurrent(&popped));
    assert(popped == expected_);
  }

 private:
  CUcontext expected_{};
};

void materialize_point_wkt_literal_live(cugeo_geometry_cuda_context* context)
{
  cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
  std::string wkt = " \tpoint\r\n( -1. 2E+1 ) \n";
  std::string detail{kPointWktLiteralDetail};
  auto const digest = geometry_wkt_literal_type_digest(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(digest.has_value());
  auto bytes = [](std::string const& value) {
    return cugeo_geometry_cudf_bytes{reinterpret_cast<std::uint8_t const*>(value.data()),
                       value.size()};
  };
  auto& literal = fixture.operations[2];
  literal.operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
  literal.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
  literal.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  literal.type_digest = *digest;
  literal.nullable = 0;
  literal.value_valid = 1;
  literal.value_bits = 0;
  literal.semantic_name = bytes(wkt);
  literal.semantic_detail = bytes(detail);

  ProgramExecutionSchema schema{std::pmr::get_default_resource(),
                                fixture.descriptor};
  assert(schema.geometry_literals().size() == 1);
  auto first = materialize_geometry_literal(
      context, schema, schema.geometry_literals().front());
  auto second = materialize_geometry_literal(
      context, schema, schema.geometry_literals().front());
  assert(first.get() != nullptr);
  assert(second.get() != nullptr);

  auto first_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto second_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo::geometry::cuda::check(
      cugeo_geometry_cuda_geometry_get_info(context, first.get(), &first_info, &diagnostic),
      diagnostic);
  cugeo::geometry::cuda::check(
      cugeo_geometry_cuda_geometry_get_info(context, second.get(), &second_info, &diagnostic),
      diagnostic);
  assert(first_info.kind == CUGEO_GEOMETRY_CUDA_POINT);
  assert(first_info.rows == 1);
  assert(first_info.parts == 0);
  assert(first_info.rings == 0);
  assert(first_info.vertices == 1);
  assert(first_info.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING);
  assert(first_info.identity.hi != 0 && first_info.identity.lo != 0);
  assert(first_info.identity.hi == second_info.identity.hi);
  assert(first_info.identity.lo == second_info.identity.lo);
}

void materialize_polygon_wkt_literal_live(cugeo_geometry_cuda_context* context)
{
  cugeo::geometry::cudf::test::ExpressionProgramFixture fixture;
  std::string wkt =
      "POLYGON((0 0, 4 0, 4 4, 0 4, 0 0),"
      "(1 1, 1 2, 2 1, 1 1))";
  std::string detail{kPolygonWktLiteralDetail};
  auto const digest = geometry_wkt_literal_type_digest(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON);
  assert(digest.has_value());
  auto bytes = [](std::string const& value) {
    return cugeo_geometry_cudf_bytes{reinterpret_cast<std::uint8_t const*>(value.data()),
                       value.size()};
  };
  auto& literal = fixture.operations[2];
  literal.operation_kind = CUGEO_GEOMETRY_CUDF_OP_LITERAL;
  literal.semantic_kind = CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL;
  literal.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  literal.type_digest = *digest;
  literal.nullable = 0;
  literal.value_valid = 1;
  literal.value_bits = 0;
  literal.semantic_name = bytes(wkt);
  literal.semantic_detail = bytes(detail);

  ProgramExecutionSchema schema{std::pmr::get_default_resource(),
                                fixture.descriptor};
  assert(schema.geometry_literals().size() == 1);
  auto geometry = materialize_geometry_literal(
      context, schema, schema.geometry_literals().front());
  assert(geometry.get() != nullptr);

  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo::geometry::cuda::check(
      cugeo_geometry_cuda_geometry_get_info(context, geometry.get(), &info, &diagnostic),
      diagnostic);
  assert(info.kind == CUGEO_GEOMETRY_CUDA_REGION);
  assert(info.rows == 1);
  assert(info.parts == 1);
  assert(info.rings == 2);
  assert(info.vertices == 9);
  assert(info.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING);

  std::array<double, 12> point_coordinates{
      0.5, 0.5, 0.0, 0.0, 1.25, 1.25, 0.0, 0.0, 1.0, 1.5, 0.0, 0.0};
  std::array<std::uint8_t, 3> point_states{
      CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
  std::array<std::uint8_t, 3> point_dimensions{
      CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY};
  auto point_descriptor = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  point_descriptor.kind = CUGEO_GEOMETRY_CUDA_POINT;
  point_descriptor.rows = point_coordinates.size() / 4;
  point_descriptor.vertices = point_descriptor.rows;
  point_descriptor.coordinate_stride_bytes = 4 * sizeof(double);
  point_descriptor.coordinates_bytes =
      point_coordinates.size() * sizeof(point_coordinates.front());
  point_descriptor.states_bytes = point_states.size();
  point_descriptor.dimensions_bytes = point_dimensions.size();
  point_descriptor.coordinates = point_coordinates.data();
  point_descriptor.states = point_states.data();
  point_descriptor.dimensions = point_dimensions.data();
  point_descriptor.identity.hi = 0x51a7;
  point_descriptor.identity.assurance_hi = point_descriptor.identity.hi;
  point_descriptor.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  auto raw_points = static_cast<cugeo_geometry_cuda_geometry*>(nullptr);
  cugeo::geometry::cuda::check(
      cugeo_geometry_cuda_geometry_upload(context, &point_descriptor, &raw_points,
                            &diagnostic),
      diagnostic);
  cugeo::geometry::cuda::geometry points{raw_points};

  std::array<std::uint64_t, 3> targets{0, 0, 0};
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pairs_request>();
  request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
  request.targets = targets.data();
  request.target_count = targets.size();
  auto raw_result = static_cast<cugeo_geometry_cuda_result*>(nullptr);
  cugeo::geometry::cuda::check(
      cugeo_geometry_cuda_evaluate_pairs(context, points.get(), geometry.get(), &request,
                           &raw_result, nullptr, &diagnostic),
      diagnostic);
  cugeo::geometry::cuda::result result{raw_result};
  std::array<std::uint8_t, 3> values{};
  std::array<std::uint8_t, 3> validity{};
  cugeo::geometry::cuda::check(
      cugeo_geometry_cuda_result_copy_booleans_host(result.get(), values.data(),
                                      validity.data(), values.size(),
                                      &diagnostic),
      diagnostic);
  assert(validity == (std::array<std::uint8_t, 3>{1, 1, 1}));
  assert(values == (std::array<std::uint8_t, 3>{1, 0, 1}));
}

}

int main()
{
  auto context = cugeo::geometry::cuda::create_context(context_options());
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CUcontext primary{};
  std::int32_t ordinal{-1};
  cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(
                          context.get(), &primary, &ordinal, &diagnostic),
                      diagnostic);
  assert(primary != nullptr && ordinal == 0);
  CurrentContext current(primary);
  materialize_point_wkt_literal_live(context.get());
  materialize_polygon_wkt_literal_live(context.get());
  std::cout << "live geometry literal: ok\n";
  return 0;
}
