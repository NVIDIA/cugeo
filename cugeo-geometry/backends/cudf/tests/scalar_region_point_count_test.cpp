// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Operator contract for the reusable scalar-region point count used by the
// filtered scalar spatial CountRows topology (SpatialBench Q2 shape).
#include "api_boundary.hpp"
#include "scalar_region_point_count.hpp"

#include <cugeo/geometry/cuda/api.hpp>

#include <cudf/types.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>

using namespace cugeo::geometry::cudf::detail;

namespace {

void expect(bool condition, char const* message)
{
  if (!condition) {
    std::cerr << "scalar_region_point_count_test: " << message << '\n';
    std::exit(1);
  }
}

template <class T>
T descriptor()
{
  T value{};
  value.struct_size = sizeof(T);
  return value;
}

void check(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic)
{
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    std::cerr << "cugeo-geometry-cuda status " << status << ": " << diagnostic.message << '\n';
    std::exit(1);
  }
}

cugeo_geometry_cudf_status status_of(auto&& call)
{
  try {
    call();
  } catch (StatusError const& error) {
    return error.status();
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

}

int main()
{
  if (cudaFree(nullptr) != cudaSuccess) return 1;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.owned_device_bytes = std::uint64_t{64} << 20;

  options.host_output_bytes = 1 << 20;
  options.output_rows = 1024;
  options.point_tile = 128;
  options.work_per_launch = 128;
  cugeo_geometry_cuda_context* context{};
  check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context, &diagnostic), diagnostic);

  // Points: inside region 0, on its boundary, inside region 1, NULL, outside.
  std::array<double, 20> point_coordinates{0.5, 0.5, 0, 0, 1.0, 0.25, 0, 0, 2.5, 2.5, 0, 0,
                                           0.5, 0.5, 0, 0, 9.0, 9.0, 0, 0};
  std::array<std::uint8_t, 5> point_states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                           CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY};
  std::array<std::uint8_t, 5> point_dimensions{};
  auto points_desc = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  points_desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
  points_desc.rows = points_desc.vertices = point_states.size();
  points_desc.coordinate_stride_bytes = 32;
  points_desc.coordinates_bytes = sizeof(point_coordinates);
  points_desc.states_bytes = points_desc.dimensions_bytes = point_states.size();
  points_desc.coordinates = point_coordinates.data();
  points_desc.states = point_states.data();
  points_desc.dimensions = point_dimensions.data();
  points_desc.identity = {1101, 0, 1101, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM};
  cugeo_geometry_cuda_geometry* points{};
  check(cugeo_geometry_cuda_geometry_upload(context, &points_desc, &points, &diagnostic), diagnostic);

  // Regions: 0 unit square, 1 square [2,3]^2, 2 NULL.
  std::array<double, 40> region_coordinates{0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0,
                                            0, 0, 0, 0, 2, 2, 0, 0, 3, 2, 0, 0, 3, 3, 0, 0,
                                            2, 3, 0, 0, 2, 2, 0, 0};
  std::array<std::uint8_t, 3> region_states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL};
  std::array<std::uint8_t, 3> region_families{3, 3, 3};
  std::array<std::uint8_t, 3> region_dimensions{};
  std::array<std::uint64_t, 4> row_parts{0, 1, 2, 2};
  std::array<std::uint64_t, 3> part_rings{0, 1, 2};
  std::array<std::uint64_t, 3> ring_coordinates{0, 5, 10};
  auto regions_desc = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  regions_desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
  regions_desc.rows = region_states.size();
  regions_desc.parts = 2;
  regions_desc.rings = 2;
  regions_desc.vertices = 10;
  regions_desc.coordinate_stride_bytes = 32;
  regions_desc.coordinates_bytes = sizeof(region_coordinates);
  regions_desc.states_bytes = regions_desc.dimensions_bytes = regions_desc.families_bytes =
      region_states.size();
  regions_desc.row_parts_bytes = sizeof(row_parts);
  regions_desc.part_rings_bytes = sizeof(part_rings);
  regions_desc.ring_coordinates_bytes = sizeof(ring_coordinates);
  regions_desc.coordinates = region_coordinates.data();
  regions_desc.states = region_states.data();
  regions_desc.families = region_families.data();
  regions_desc.dimensions = region_dimensions.data();
  regions_desc.row_parts = row_parts.data();
  regions_desc.part_rings = part_rings.data();
  regions_desc.ring_coordinates = ring_coordinates.data();
  regions_desc.identity = {1102, 0, 1102, 0, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM};
  cugeo_geometry_cuda_geometry* regions{};
  check(cugeo_geometry_cuda_geometry_upload(context, &regions_desc, &regions, &diagnostic), diagnostic);

  auto request = [&](std::optional<std::uint64_t> row, std::uint32_t operation) {
    return ScalarRegionPointCountRequest{context, points, regions, point_states.size(),
                                         region_states.size(), row, operation,
                                         CUGEO_GEOMETRY_CUDA_POINT_REGION};
  };

  // NULL scalar (zero selected rows): count zero and nothing is submitted.
  {
    auto result = execute_scalar_region_point_count(request(std::nullopt, CUGEO_GEOMETRY_CUDA_INTERSECTS));
    expect(!result.evaluated, "NULL scalar must not submit spatial work");
    expect(result.stats.kernel_launches == 0 && result.spatial_peak_bytes == 0,
           "NULL scalar must not allocate or launch");
    expect(result.count == 0, "NULL scalar counts zero");
  }
  // Selected row identity: region 0 includes its boundary under Intersects.
  {
    auto result = execute_scalar_region_point_count(request(0, CUGEO_GEOMETRY_CUDA_INTERSECTS));
    expect(result.evaluated && result.count == 2, "region 0 Intersects count");
    expect(result.stats.kernel_launches == 3,
           "one bounds launch, one fused count launch and its exact-retry launch");
  }
  // Within excludes the boundary point.
  {
    auto result = execute_scalar_region_point_count(request(0, CUGEO_GEOMETRY_CUDA_WITHIN));
    expect(result.count == 1, "region 0 Within excludes boundary");
  }
  // A different selected row counts only its own points.
  {
    auto result = execute_scalar_region_point_count(request(1, CUGEO_GEOMETRY_CUDA_INTERSECTS));
    expect(result.count == 1, "region 1 Intersects count");
  }
  // A selected row whose geometry is NULL: every predicate is NULL.
  {
    auto result = execute_scalar_region_point_count(request(2, CUGEO_GEOMETRY_CUDA_INTERSECTS));
    expect(result.evaluated && result.count == 0, "NULL region geometry counts zero");
  }
  expect(status_of([&] {
           (void)execute_scalar_region_point_count(request(3, CUGEO_GEOMETRY_CUDA_INTERSECTS));
         }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
         "selected row outside the region domain");
  expect(status_of([&] {
           (void)execute_scalar_region_point_count(request(0, CUGEO_GEOMETRY_CUDA_DWITHIN));
         }) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
         "DWithin is not a scalar-region topology operation");
  expect(status_of([&] {
           auto bad = request(0, CUGEO_GEOMETRY_CUDA_INTERSECTS);
           bad.points = nullptr;
           (void)execute_scalar_region_point_count(bad);
         }) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
         "missing point geometry");

  cugeo_geometry_cuda_geometry_release(points);
  cugeo_geometry_cuda_geometry_release(regions);
  cugeo_geometry_cuda_context_release(context);
  std::cout << "scalar_region_point_count_test: ok\n";
  return 0;
}
