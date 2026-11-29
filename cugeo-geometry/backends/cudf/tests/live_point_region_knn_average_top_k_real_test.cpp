// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_point_region_knn_average_top_k_fake.hpp"
#include "point_region_knn_target_index.hpp"

#include <cugeo/geometry/cuda/api.hpp>

namespace knn_average_top_k_test {

namespace {

void sdk(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic)
{
  (void)diagnostic;
  assert(status == CUGEO_GEOMETRY_CUDA_SUCCESS);
}

struct OracleBox final {
  double xmin{}, ymin{}, xmax{}, ymax{};
  bool present{};
};

double box_distance(double x, double y, OracleBox const& box)
{
  auto const dx = std::max({box.xmin - x, 0.0, x - box.xmax});
  auto const dy = std::max({box.ymin - y, 0.0, y - box.ymax});
  return std::sqrt(dx * dx + dy * dy);
}

struct RealKnnCase final {
  std::vector<std::array<double, 2>> points;
  std::vector<std::int64_t> keys;
  std::vector<OracleBox> boxes;
};

RealKnnCase real_knn_case()
{
  RealKnnCase data;
  for (int row = 0; row < 48; ++row) {
    auto const angle = double(row) * 0.37;
    data.points.push_back({40.0 + 30.0 * std::cos(angle),
                           40.0 + 30.0 * std::sin(angle)});
    // Injective and not in row order.
    data.keys.push_back(1000 + (row * 29) % 48);
  }
  for (int row = 0; row < 90; ++row) {
    auto const x = double((row * 37) % 90);
    auto const y = double((row * 53) % 90);
    data.boxes.push_back({x, y, x + 0.75, y + 0.5, true});
  }
  // NULL and EMPTY targets are never neighbors.
  data.boxes.push_back({});
  data.boxes.push_back({});
  return data;
}

cugeo_geometry_cuda_geometry* upload_real_points(cugeo_geometry_cuda_context* context,
                                   RealKnnCase const& data)
{
  std::vector<double> coordinates;
  for (auto const& point : data.points) {
    coordinates.insert(coordinates.end(), {point[0], point[1], 0.0, 0.0});
  }
  std::vector<std::uint8_t> states(data.points.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY);
  std::vector<std::uint8_t> dimensions(data.points.size(), CUGEO_GEOMETRY_CUDA_XY);
  auto input = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  input.kind = CUGEO_GEOMETRY_CUDA_POINT;
  input.rows = input.vertices = data.points.size();
  input.coordinate_stride_bytes = 4 * sizeof(double);
  input.coordinates = coordinates.data();
  input.coordinates_bytes = coordinates.size() * sizeof(double);
  input.states = states.data();
  input.states_bytes = states.size();
  input.dimensions = dimensions.data();
  input.dimensions_bytes = dimensions.size();
  input.identity = {501, 502, 501, 502, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM};
  cugeo_geometry_cuda_geometry* output{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  sdk(cugeo_geometry_cuda_geometry_upload(context, &input, &output, &diagnostic), diagnostic);
  return output;
}

cugeo_geometry_cuda_geometry* upload_real_regions(cugeo_geometry_cuda_context* context,
                                    RealKnnCase const& data,
                                    std::uint64_t identity = 701)
{
  std::vector<double> coordinates;
  std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
  std::vector<std::uint8_t> states, families, dimensions;
  for (std::size_t row = 0; row < data.boxes.size(); ++row) {
    auto const& box = data.boxes[row];
    families.push_back(3);
    dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    if (!box.present) {
      states.push_back(row + 1 == data.boxes.size() ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NULL);
      row_parts.push_back(part_rings.size() - 1);
      continue;
    }
    states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
    for (auto const& [x, y] : std::array<std::array<double, 2>, 5>{
             {{box.xmin, box.ymin}, {box.xmax, box.ymin},
              {box.xmax, box.ymax}, {box.xmin, box.ymax},
              {box.xmin, box.ymin}}}) {
      coordinates.insert(coordinates.end(), {x, y, 0.0, 0.0});
    }
    ring_coordinates.push_back(coordinates.size() / 4);
    part_rings.push_back(ring_coordinates.size() - 1);
    row_parts.push_back(part_rings.size() - 1);
  }
  auto input = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  input.kind = CUGEO_GEOMETRY_CUDA_REGION;
  input.rows = states.size();
  input.parts = part_rings.size() - 1;
  input.rings = ring_coordinates.size() - 1;
  input.vertices = coordinates.size() / 4;
  input.coordinate_stride_bytes = 4 * sizeof(double);
  input.coordinates = coordinates.data();
  input.coordinates_bytes = coordinates.size() * sizeof(double);
  input.states = states.data();
  input.states_bytes = states.size();
  input.dimensions = dimensions.data();
  input.dimensions_bytes = dimensions.size();
  input.families = families.data();
  input.families_bytes = families.size();
  input.row_parts = row_parts.data();
  input.row_parts_bytes = row_parts.size() * sizeof(std::uint64_t);
  input.part_rings = part_rings.data();
  input.part_rings_bytes = part_rings.size() * sizeof(std::uint64_t);
  input.ring_coordinates = ring_coordinates.data();
  input.ring_coordinates_bytes = ring_coordinates.size() * sizeof(std::uint64_t);
  input.identity = {identity, identity + 1, identity, identity + 1,
                    CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM};
  cugeo_geometry_cuda_geometry* output{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  sdk(cugeo_geometry_cuda_geometry_upload(context, &input, &output, &diagnostic), diagnostic);
  return output;
}

void real_lease_quarantine(void*, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease>) noexcept
{
  assert(false && "real provider lease release failed");
}

}

// Q12-shaped AVG over the k nearest targets with the real provider, compared
// with a CPU oracle. Every k takes the branch-and-bound accelerator; a k
// above the target count proves no certificate, so every query row runs the
// exact fixed-k cursor.
void real_provider_matches_oracle_for_every_k(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto const data = real_knn_case();
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.device_ordinal = 0;
  options.owned_device_bytes = 512ULL << 20U;

  options.host_output_bytes = 16ULL << 20U;
  options.output_rows = 64;
  options.point_tile = 8;
  options.work_per_launch = 1024;
  cugeo_geometry_cuda_context* spatial{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  sdk(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &spatial, &diagnostic), diagnostic);
  auto* points = upload_real_points(spatial, data);
  auto* regions = upload_real_regions(spatial, data);

  auto key_column = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT64},
      static_cast<::cudf::size_type>(data.keys.size()),
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  runtime(cudaMemcpyAsync(key_column->mutable_view().data<std::int64_t>(),
                          data.keys.data(),
                          data.keys.size() * sizeof(std::int64_t),
                          cudaMemcpyHostToDevice, stream.get()));
  ::cudf::table_view const keys{{key_column->view()}};

  constexpr std::uint64_t limit = 10;
  for (std::uint64_t const k : {5ULL, 32ULL, 33ULL, 40ULL, 89ULL, 90ULL, 100ULL}) {
    // Oracle: AVG of the k smallest distances to present targets, then
    // AVG DESC, key ASC, LIMIT.
    std::vector<std::pair<double, std::int64_t>> expected;
    for (std::size_t row = 0; row < data.points.size(); ++row) {
      std::vector<double> distances;
      for (auto const& box : data.boxes) {
        if (box.present) {
          distances.push_back(
              box_distance(data.points[row][0], data.points[row][1], box));
        }
      }
      std::sort(distances.begin(), distances.end());
      auto const count = std::min<std::size_t>(k, distances.size());
      double sum{};
      for (std::size_t index = 0; index < count; ++index) sum += distances[index];
      expected.push_back({sum / double(count), data.keys[row]});
    }
    std::sort(expected.begin(), expected.end(), [](auto const& a, auto const& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    expected.resize(limit);

    LifetimeState lifetime{context};
    PointRegionKnnAverageTopKRequest request{
        spatial, points, regions, &keys, 1,
        data.points.size(), data.boxes.size(), CUGEO_GEOMETRY_CUDA_KNN_PLANAR, k, 64, limit,
        {0x9100, k}, {0x9200, k},
        context, 0, CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP};
    KnnTargetIndex const target_index{spatial, regions, data.boxes.size()};
    request.target_index = target_index.get();
    request.ordered_average = g_ordered_average;
    auto result = execute_point_region_knn_average_top_k(
        request, stream, resource, lifetime_ops(lifetime),
        {real_lease_quarantine, nullptr});
    auto const view = result.view();
    assert(view.num_columns() == 2);
    assert(static_cast<std::uint64_t>(view.num_rows()) == limit);
    auto const actual_keys = copy_int64(view.column(0), stream);
    auto const actual_averages = copy_double(view.column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    for (std::size_t row = 0; row < limit; ++row) {
      assert(actual_keys[row] == expected[row].second);
      auto const tolerance = 1e-12 * std::max(1.0, std::fabs(expected[row].first));
      assert(std::fabs(actual_averages[row] - expected[row].first) <= tolerance);
    }
    auto const& telemetry = result.telemetry();
    assert(telemetry.provider.k == k);
    assert(telemetry.final_rows == limit);
    assert(telemetry.branch_bound_admitted == 1);
    // With fewer than k targets no certificate is finite, so no query row
    // can be pruned.
    if (k > 90) {
      assert(telemetry.certificate_provider.finite_certificates == 0);
      assert(telemetry.exact_query_rows == data.points.size());
    }
    expect_lifetime_retired(lifetime);
  }
  cugeo_geometry_cuda_geometry_release(regions);
  cugeo_geometry_cuda_geometry_release(points);
  cugeo_geometry_cuda_context_release(spatial);
}

// The target index's key version is checked against the target geometry's
// identity: an index prepared over a second upload of the same rows, under
// another identity, is refused as the operation's check refuses it.
void real_index_over_another_geometry_is_refused(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto const data = real_knn_case();
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.device_ordinal = 0;
  options.owned_device_bytes = 512ULL << 20U;
  options.host_output_bytes = 16ULL << 20U;
  options.output_rows = 64;
  options.point_tile = 8;
  options.work_per_launch = 1024;
  cugeo_geometry_cuda_context* spatial{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  sdk(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &spatial, &diagnostic), diagnostic);
  auto* points = upload_real_points(spatial, data);
  auto* regions = upload_real_regions(spatial, data);
  auto* other = upload_real_regions(spatial, data, 801);

  auto key_column = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT64},
      static_cast<::cudf::size_type>(data.keys.size()),
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  runtime(cudaMemcpyAsync(key_column->mutable_view().data<std::int64_t>(),
                          data.keys.data(),
                          data.keys.size() * sizeof(std::int64_t),
                          cudaMemcpyHostToDevice, stream.get()));
  ::cudf::table_view const keys{{key_column->view()}};

  {
    KnnTargetIndex const other_index{spatial, other, data.boxes.size()};
    LifetimeState lifetime{context};
    PointRegionKnnAverageTopKRequest request{
        spatial, points, regions, &keys, 1,
        data.points.size(), data.boxes.size(), CUGEO_GEOMETRY_CUDA_KNN_PLANAR, 5, 64, 10,
        {0x9100, 5}, {0x9200, 5},
        context, 0, CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP};
    request.target_index = other_index.get();
    request.ordered_average = g_ordered_average;
    expect_status(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, [&] {
      (void)execute_point_region_knn_average_top_k(
          request, stream, resource, lifetime_ops(lifetime),
          {real_lease_quarantine, nullptr});
    });
    expect_lifetime_retired(lifetime);
  }
  cugeo_geometry_cuda_geometry_release(other);
  cugeo_geometry_cuda_geometry_release(regions);
  cugeo_geometry_cuda_geometry_release(points);
  cugeo_geometry_cuda_context_release(spatial);
}

}
