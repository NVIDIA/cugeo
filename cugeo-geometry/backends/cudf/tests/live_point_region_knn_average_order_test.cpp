// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "point_region_knn_average_top_k.hpp"
#include "point_region_knn_target_index.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

using namespace cugeo::geometry::cudf::detail;
using knn_average_top_k_test::KnnTargetIndex;

namespace {

void check(bool condition, char const* message)
{
  if (!condition) {
    std::fprintf(stderr, "knn_average_order_test: %s\n", message);
    std::exit(1);
  }
}

std::uint64_t checks{};
void expect(bool condition, char const* message)
{
  ++checks;
  check(condition, message);
}

class PrimaryContext final {
 public:
  PrimaryContext()
  {
    check(cuInit(0) == CUDA_SUCCESS, "cuInit");
    check(cuDeviceGet(&device_, 0) == CUDA_SUCCESS, "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context_, device_) == CUDA_SUCCESS,
          "retain primary context");
    check(cuCtxPushCurrent(context_) == CUDA_SUCCESS, "push context");
  }
  PrimaryContext(PrimaryContext const&) = delete;
  PrimaryContext& operator=(PrimaryContext const&) = delete;
  ~PrimaryContext()
  {
    CUcontext popped{};
    cuCtxPopCurrent(&popped);
    cuDevicePrimaryCtxRelease(device_);
  }
  [[nodiscard]] CUcontext get() const noexcept { return context_; }

 private:
  CUdevice device_{};
  CUcontext context_{};
};

// Minimal checked-gather lifetime: one context and resource reference, one
// primary-context entry, never a quarantine.
struct LifetimeState final {
  CUcontext context{};
  std::uint32_t context_references{};
  std::uint32_t resource_references{};
  std::uint32_t context_depth{};
  CheckedGatherQuarantine* quarantined{};
};

cugeo_geometry_cudf_status retain_context(void* state) noexcept
{
  ++static_cast<LifetimeState*>(state)->context_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status release_context(void* state) noexcept
{
  auto& lifetime = *static_cast<LifetimeState*>(state);
  if (lifetime.context_references != 1) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  --lifetime.context_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status retain_resource(void* state) noexcept
{
  ++static_cast<LifetimeState*>(state)->resource_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status release_resource(void* state) noexcept
{
  auto& lifetime = *static_cast<LifetimeState*>(state);
  if (lifetime.resource_references != 1) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  --lifetime.resource_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status enter_primary(void* state) noexcept
{
  auto& lifetime = *static_cast<LifetimeState*>(state);
  if (lifetime.context_depth != 0 ||
      cuCtxPushCurrent(lifetime.context) != CUDA_SUCCESS) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  lifetime.context_depth = 1;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status leave_primary(void* state) noexcept
{
  auto& lifetime = *static_cast<LifetimeState*>(state);
  CUcontext popped{};
  if (lifetime.context_depth != 1 || cuCtxPopCurrent(&popped) != CUDA_SUCCESS ||
      popped != lifetime.context) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  lifetime.context_depth = 0;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
void gather_quarantine(void* state, CheckedGatherQuarantine* closure) noexcept
{
  static_cast<LifetimeState*>(state)->quarantined = closure;
}
CheckedGatherLifetimeOps lifetime_ops(LifetimeState& state)
{
  return {retain_context, release_context, retain_resource, release_resource,
          enter_primary,  leave_primary,   gather_quarantine, &state,
          &state,         &state};
}
void expect_lifetime_retired(LifetimeState const& state)
{
  expect(state.context_references == 0 && state.resource_references == 0 &&
             state.context_depth == 0 && state.quarantined == nullptr,
         "checked-gather lifetime retired");
}
void real_lease_quarantine(void*, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease>) noexcept
{
  check(false, "real provider lease release failed");
}

void sdk(cugeo_geometry_cuda_status status, char const* subject)
{
  check(status == CUGEO_GEOMETRY_CUDA_SUCCESS, subject);
}

// A target: a closed axis-aligned box ring (zero width or height gives a
// zero-area polygon), an open LineString, NULL or EMPTY.
struct Target final {
  enum class Kind { box, line, null, empty } kind{Kind::box};
  double xmin{}, ymin{}, xmax{}, ymax{};
};

double box_distance(double x, double y, Target const& box)
{
  auto const dx = std::max({box.xmin - x, 0.0, x - box.xmax});
  auto const dy = std::max({box.ymin - y, 0.0, y - box.ymax});
  return std::sqrt(dx * dx + dy * dy);
}

// A NaN x coordinate stands for a NULL Point.
using Point = std::array<double, 2>;

cugeo_geometry_cuda_geometry* upload_points(cugeo_geometry_cuda_context* context,
                              std::vector<Point> const& points,
                              std::uint64_t identity)
{
  std::vector<double> coordinates;
  std::vector<std::uint8_t> states;
  for (auto const& point : points) {
    auto const null = std::isnan(point[0]);
    coordinates.insert(coordinates.end(), {null ? 0.0 : point[0],
                                           null ? 0.0 : point[1], 0.0, 0.0});
    states.push_back(null ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_NONEMPTY);
  }
  std::vector<std::uint8_t> dimensions(points.size(), CUGEO_GEOMETRY_CUDA_XY);
  auto input = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  input.kind = CUGEO_GEOMETRY_CUDA_POINT;
  input.rows = input.vertices = points.size();
  input.coordinate_stride_bytes = 4 * sizeof(double);
  input.coordinates = coordinates.data();
  input.coordinates_bytes = coordinates.size() * sizeof(double);
  input.states = states.data();
  input.states_bytes = states.size();
  input.dimensions = dimensions.data();
  input.dimensions_bytes = dimensions.size();
  input.identity = {identity, identity + 1, identity, identity + 1,
                    CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM};
  cugeo_geometry_cuda_geometry* output{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  sdk(cugeo_geometry_cuda_geometry_upload(context, &input, &output, &diagnostic),
      "upload points");
  return output;
}

cugeo_geometry_cuda_geometry* upload_targets(cugeo_geometry_cuda_context* context,
                               std::vector<Target> const& targets,
                               std::uint64_t identity)
{
  std::vector<double> coordinates;
  std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
  std::vector<std::uint8_t> states, families, dimensions;
  for (auto const& target : targets) {
    families.push_back(target.kind == Target::Kind::line ? 2 : 3);
    dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    if (target.kind == Target::Kind::null ||
        target.kind == Target::Kind::empty) {
      states.push_back(target.kind == Target::Kind::null ? CUGEO_GEOMETRY_CUDA_NULL
                                                         : CUGEO_GEOMETRY_CUDA_EMPTY);
      row_parts.push_back(part_rings.size() - 1);
      continue;
    }
    states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
    std::vector<Point> sequence;
    if (target.kind == Target::Kind::line) {
      sequence = {{target.xmin, target.ymin}, {target.xmax, target.ymax}};
    } else {
      sequence = {{target.xmin, target.ymin}, {target.xmax, target.ymin},
                  {target.xmax, target.ymax}, {target.xmin, target.ymax},
                  {target.xmin, target.ymin}};
    }
    for (auto const& [x, y] : sequence) {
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
  input.ring_coordinates_bytes =
      ring_coordinates.size() * sizeof(std::uint64_t);
  input.identity = {identity, identity + 1, identity, identity + 1,
                    CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM};
  cugeo_geometry_cuda_geometry* output{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  sdk(cugeo_geometry_cuda_geometry_upload(context, &input, &output, &diagnostic),
      "upload targets");
  return output;
}

template <typename T>
std::unique_ptr<::cudf::column> key_column(
    std::vector<std::optional<T>> const& keys, ::cudf::type_id type,
    ::cuda::stream_ref stream)
{
  auto const rows = static_cast<::cudf::size_type>(keys.size());
  std::vector<T> values;
  std::vector<::cudf::bitmask_type> mask(
      ::cudf::bitmask_allocation_size_bytes(rows) / sizeof(::cudf::bitmask_type));
  ::cudf::size_type nulls{};
  for (std::size_t row = 0; row < keys.size(); ++row) {
    values.push_back(keys[row].value_or(T{}));
    if (keys[row].has_value()) {
      mask[row / 32] |= ::cudf::bitmask_type{1} << (row % 32);
    } else {
      ++nulls;
    }
  }
  rmm::device_buffer device_values{values.size() * sizeof(T), stream};
  rmm::device_buffer device_mask{
      nulls == 0 ? 0 : mask.size() * sizeof(mask[0]), stream};
  if (!values.empty()) {
    check(cudaMemcpyAsync(device_values.data(), values.data(), device_values.size(),
                          cudaMemcpyHostToDevice, stream.get()) == cudaSuccess,
          "upload key values");
  }
  if (device_mask.size() != 0) {
    check(cudaMemcpyAsync(device_mask.data(), mask.data(), device_mask.size(),
                          cudaMemcpyHostToDevice, stream.get()) == cudaSuccess,
          "upload key validity");
  }
  // The fixture's host vectors must outlive their asynchronous uploads.
  check(cudaStreamSynchronize(stream.get()) == cudaSuccess, "retire key uploads");
  return std::make_unique<::cudf::column>(::cudf::data_type{type}, rows,
                                       std::move(device_values), std::move(device_mask), nulls);
}

template <typename T>
std::vector<std::optional<T>> copy_keys(::cudf::column_view const& column,
                                        ::cuda::stream_ref stream)
{
  std::vector<T> values(static_cast<std::size_t>(column.size()));
  std::vector<::cudf::bitmask_type> mask(
      ::cudf::bitmask_allocation_size_bytes(column.size() + column.offset()) /
      sizeof(::cudf::bitmask_type));
  check(cudaMemcpyAsync(values.data(), column.data<T>(), values.size() * sizeof(T),
                        cudaMemcpyDeviceToHost, stream.get()) == cudaSuccess,
        "copy key values");
  if (column.nullable()) {
    check(cudaMemcpyAsync(mask.data(), column.null_mask(),
                          mask.size() * sizeof(mask[0]), cudaMemcpyDeviceToHost,
                          stream.get()) == cudaSuccess,
          "copy key validity");
  }
  check(cudaStreamSynchronize(stream.get()) == cudaSuccess, "copy keys");
  std::vector<std::optional<T>> keys;
  for (std::size_t row = 0; row < values.size(); ++row) {
    auto const bit = row + static_cast<std::size_t>(column.offset());
    auto const valid =
        !column.nullable() || ((mask[bit / 32] >> (bit % 32)) & 1U) != 0;
    keys.push_back(valid ? std::optional<T>{values[row]} : std::nullopt);
  }
  return keys;
}

// PostgreSQL key equality and order: NULL equals NULL; for float8 NaN
// equals NaN and sorts above every number, and -0 equals +0.
template <typename T>
bool key_equal(std::optional<T> const& a, std::optional<T> const& b)
{
  if (!a.has_value() || !b.has_value()) return a.has_value() == b.has_value();
  if constexpr (std::is_floating_point_v<T>) {
    if (std::isnan(*a) || std::isnan(*b)) {
      return std::isnan(*a) && std::isnan(*b);
    }
  }
  return *a == *b;
}

// Negative when a precedes b under the requested key order.
template <typename T>
int key_compare(std::optional<T> const& a, std::optional<T> const& b,
                PointRegionKnnKeyOrder order)
{
  if (key_equal(a, b)) return 0;
  if (!a.has_value()) return order.nulls_first ? -1 : 1;
  if (!b.has_value()) return order.nulls_first ? 1 : -1;
  bool less{};
  if constexpr (std::is_floating_point_v<T>) {
    less = std::isnan(*b) || (!std::isnan(*a) && *a < *b);
  } else {
    less = *a < *b;
  }
  return (less != order.descending) ? -1 : 1;
}

template <typename T>
struct Group final {
  std::optional<T> key;
  double sum{};
  double count{};
  double average() const { return sum / count; }
};

// Exhaustive oracle: every query row contributes its k nearest present
// targets to its key's group, in query-row order.
template <typename T>
std::vector<Group<T>> oracle(std::vector<Point> const& points,
                             std::vector<std::optional<T>> const& keys,
                             std::vector<Target> const& targets,
                             std::uint64_t k)
{
  std::vector<Group<T>> groups;
  for (std::size_t row = 0; row < points.size(); ++row) {
    std::vector<double> distances;
    for (auto const& target : targets) {
      if (target.kind == Target::Kind::box && !std::isnan(points[row][0])) {
        distances.push_back(box_distance(points[row][0], points[row][1],
                                         target));
      }
    }
    std::sort(distances.begin(), distances.end());
    distances.resize(std::min<std::size_t>(k, distances.size()));
    auto group = std::find_if(groups.begin(), groups.end(), [&](auto& g) {
      return key_equal(g.key, keys[row]);
    });
    if (group == groups.end()) {
      groups.push_back({keys[row]});
      group = std::prev(groups.end());
    }
    for (auto const distance : distances) {
      group->sum += distance;
      group->count += 1;
    }
  }
  std::erase_if(groups, [](auto const& g) { return g.count == 0; });
  return groups;
}

// The result is complete, correctly ordered and exact to a relative 1e-12
// against the oracle; exact AVG ties (duplicate points) must follow the key
// order, including at the LIMIT boundary.
template <typename T>
void verify(std::vector<std::optional<T>> const& keys,
            std::vector<double> const& averages,
            std::vector<Group<T>> const& groups, std::uint64_t limit,
            bool descending, PointRegionKnnKeyOrder order)
{
  auto const tolerance = [](double v) {
    return 1e-12 * std::max(1.0, std::fabs(v));
  };
  auto const better = [&](double a, double b) {
    return descending ? a > b : a < b;
  };
  expect(keys.size() == std::min<std::size_t>(limit, groups.size()) &&
             averages.size() == keys.size(),
         "result cardinality");
  std::vector<bool> used(groups.size());
  std::vector<std::size_t> chosen;
  for (std::size_t row = 0; row < keys.size(); ++row) {
    auto const found = std::find_if(groups.begin(), groups.end(), [&](auto& g) {
      return key_equal(g.key, keys[row]);
    });
    expect(found != groups.end(), "result key is a group");
    auto const index = static_cast<std::size_t>(found - groups.begin());
    expect(!used[index], "result keys are distinct");
    used[index] = true;
    chosen.push_back(index);
    if (!(std::fabs(averages[row] - found->average()) <= tolerance(found->average()))) {
      std::fprintf(stderr, "AVG row %zu group %zu: got %a want %a sum %a count %a\n",
                   row, index, averages[row], found->average(), found->sum, found->count);
    }
    expect(std::fabs(averages[row] - found->average()) <=
               tolerance(found->average()),
           "result AVG matches the oracle");
    if (row != 0) {
      expect(better(averages[row - 1], averages[row]) ||
                 (averages[row - 1] == averages[row] &&
                  key_compare(keys[row - 1], keys[row], order) < 0),
             "result order");
    }
  }
  if (chosen.empty()) return;
  auto const& last = groups[chosen.back()];
  for (std::size_t index = 0; index < groups.size(); ++index) {
    if (used[index]) continue;
    auto const& group = groups[index];
    expect(!better(group.average(), last.average()) ||
               std::fabs(group.average() - last.average()) <=
                   tolerance(last.average()),
           "no better group is missing");
    if (group.average() == last.average()) {
      expect(key_compare(last.key, group.key, order) < 0,
             "an exact AVG tie at the LIMIT follows the key order");
    }
  }
}

struct Provider final {
  CUcontext cuda{};
  cugeo_geometry_cuda_context* spatial{};
};

template <typename T>
struct Outcome final {
  std::vector<std::optional<T>> keys;
  std::vector<double> averages;
  PointRegionKnnAverageTopKTelemetry telemetry{};
};

template <typename T>
Outcome<T> run(Provider const& provider, cugeo_geometry_cuda_geometry* points,
               cugeo_geometry_cuda_geometry* targets, ::cudf::column_view const& keys,
               std::uint64_t target_rows, std::uint64_t k,
               std::uint64_t limit, bool descending,
               PointRegionKnnKeyOrder order, double pruning_floor,
               ::cuda::stream_ref stream,
               rmm::device_async_resource_ref resource)
{
  ::cudf::table_view const key_table{{keys}};
  std::array<PointRegionKnnKeyOrder, 1> const orders{order};
  PointRegionKnnAverageTopKRequest request{
      provider.spatial, points, targets, &key_table, 1,
      static_cast<std::uint64_t>(keys.size()), target_rows, CUGEO_GEOMETRY_CUDA_KNN_PLANAR,
      k, 64, limit, {0x9100, k}, {0x9200, target_rows}, provider.cuda, 0,
      CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP};
  request.pruning_floor = pruning_floor;
  request.average_descending = descending;
  request.key_orders = orders;
  KnnTargetIndex const target_index{provider.spatial, targets, target_rows};
  request.target_index = target_index.get();
  LifetimeState lifetime{provider.cuda};
  auto result = execute_point_region_knn_average_top_k(
      request, stream, resource, lifetime_ops(lifetime),
      {real_lease_quarantine, nullptr});
  auto const view = result.view();
  expect(view.num_columns() == 2, "result columns");
  Outcome<T> outcome;
  outcome.keys = copy_keys<T>(view.column(0), stream);
  auto const averages = copy_keys<double>(view.column(1), stream);
  for (auto const& average : averages) {
    expect(average.has_value(), "AVG is never NULL");
    outcome.averages.push_back(average.value_or(0.0));
  }
  outcome.telemetry = result.telemetry();
  expect_lifetime_retired(lifetime);
  return outcome;
}

std::vector<Target> grid_targets()
{
  std::vector<Target> targets;
  for (int row = 0; row < 90; ++row) {
    auto const x = double((row * 37) % 90);
    auto const y = double((row * 53) % 90);
    targets.push_back({Target::Kind::box, x, y, x + 0.75, y + 0.5});
  }
  targets.push_back({Target::Kind::null});
  targets.push_back({Target::Kind::empty});
  return targets;
}

// Scattered points; every seventh repeats the previous one's coordinates,
// so its AVG ties exactly and only the key order separates the two.
std::vector<Point> scattered_points(std::size_t count, std::uint64_t seed)
{
  std::vector<Point> points;
  auto state = seed;
  auto next = [&] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return double((state >> 11) % 1000000) / 1000000.0 * 100.0 - 5.0;
  };
  for (std::size_t row = 0; row < count; ++row) {
    if (row % 7 == 6) {
      points.push_back(points.back());
    } else {
      auto const x = next();
      points.push_back({x, next()});
    }
  }
  return points;
}

// Injective INT64 keys (one NULL) through the branch-and-bound path, every
// order, several k and LIMIT values, against the exhaustive oracle.
void order_matrix(Provider const& provider, ::cuda::stream_ref stream,
                  rmm::device_async_resource_ref resource)
{
  auto const points = scattered_points(400, 3);
  auto const targets = grid_targets();
  std::vector<std::optional<std::int64_t>> keys;
  for (std::size_t row = 0; row < points.size(); ++row) {
    keys.push_back(1000 + static_cast<std::int64_t>((row * 151) % 400));
  }
  keys[13] = std::nullopt;
  auto* device_points = upload_points(provider.spatial, points, 801);
  auto* device_targets = upload_targets(provider.spatial, targets, 901);
  auto const column = key_column(keys, ::cudf::type_id::INT64, stream);
  std::uint64_t ascending_pruned_runs{};
  for (std::uint64_t const k : {1ULL, 5ULL, 10ULL, 40ULL}) {
    auto const groups = oracle(points, keys, targets, k);
    for (std::uint64_t const limit : {1ULL, 5ULL, 400ULL}) {
      for (auto const& [descending, order] :
           {std::pair{false, PointRegionKnnKeyOrder{false, false}},
            std::pair{false, PointRegionKnnKeyOrder{true, true}},
            std::pair{false, PointRegionKnnKeyOrder{false, true}},
            std::pair{true, PointRegionKnnKeyOrder{true, false}},
            std::pair{true, PointRegionKnnKeyOrder{false, false}}}) {
        auto const outcome = run<std::int64_t>(
            provider, device_points, device_targets, column->view(),
            targets.size(), k, limit, descending, order,
            -std::numeric_limits<double>::infinity(), stream, resource);
        verify(outcome.keys, outcome.averages, groups, limit, descending,
               order);
        auto const& telemetry = outcome.telemetry;
        expect(telemetry.branch_bound_admitted == 1, "branch-and-bound admitted");
        // ASC seeds on UPPER, then prunes on a range-capped LOWER pass once
        // the seeds set a threshold.
        auto const lower_pass =
            !descending && telemetry.branch_bound_used == 1;
        expect(telemetry.certificate_provider.direction ==
                       (lower_pass ? CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER
                                   : CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER) &&
                   telemetry.certificate_passes == (lower_pass ? 2u : 1u),
               "certificate passes follow the AVG direction");
        if (telemetry.branch_bound_used == 1) {
          expect(telemetry.seed_rows + telemetry.refined_seed_rows +
                         telemetry.survivor_rows + telemetry.pruned_rows ==
                     points.size(),
                 "seed + survivor + pruned rows reconcile");
        }
        if (!descending && telemetry.pruned_rows != 0) ++ascending_pruned_runs;
      }
    }
  }
  expect(ascending_pruned_runs != 0, "AVG ASC prunes with LOWER bounds");

  // An earlier chunk's winner is a ceiling for ASC: the exact limit-th AVG
  // prunes at least as much and changes nothing; non-finite values never
  // prune beyond the seed threshold.
  constexpr std::uint64_t k = 5;
  constexpr std::uint64_t limit = 5;
  auto const groups = oracle(points, keys, targets, k);
  PointRegionKnnKeyOrder const order{};
  auto const baseline = run<std::int64_t>(
      provider, device_points, device_targets, column->view(), targets.size(),
      k, limit, false, order, -std::numeric_limits<double>::infinity(),
      stream, resource);
  for (double const ceiling :
       {baseline.averages.back(), std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN(),
        baseline.averages.back() * 2.0}) {
    auto const outcome = run<std::int64_t>(
        provider, device_points, device_targets, column->view(),
        targets.size(), k, limit, false, order, ceiling, stream, resource);
    verify(outcome.keys, outcome.averages, groups, limit, false, order);
    expect(outcome.keys == baseline.keys &&
               outcome.averages == baseline.averages,
           "a pruning ceiling never changes the result");
    expect(outcome.telemetry.pruned_rows >= baseline.telemetry.pruned_rows,
           "a finite or looser ceiling never prunes less");
  }
  // A ceiling tighter than the seed threshold prunes strictly more rows when
  // the seed threshold left survivors.
  if (baseline.telemetry.survivor_rows != 0) {
    auto const outcome = run<std::int64_t>(
        provider, device_points, device_targets, column->view(),
        targets.size(), k, limit, false, order, baseline.averages.back(),
        stream, resource);
    expect(outcome.telemetry.pruning_threshold <=
               baseline.telemetry.pruning_threshold,
           "the ceiling combines with min");
  }
  cugeo_geometry_cuda_geometry_release(device_targets);
  cugeo_geometry_cuda_geometry_release(device_points);
}

// Long thin boxes keep every box-strip UPPER far above the exact distance,
// so the seed threshold leaves more survivors than seeds and AVG DESC runs
// its refinement rounds (tighter certificates, more seeds) before the exact
// survivors; the result still matches the exhaustive oracle. Injective keys
// refine rows; keys shared by four scattered rows refine every row of the
// surviving groups and rank the groups again.
void refined_branch_and_bound(Provider const& provider,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref resource)
{
  auto const points = scattered_points(600, 11);
  // Irregular offsets keep distinct points' AVGs from tying exactly.
  std::vector<Target> targets;
  for (int line = 0; line < 30; ++line) {
    auto const at = 3.0 * line + 0.37 * std::sin(1.3 * line);
    auto const across = 3.0 * line + 1.5 + 0.41 * std::cos(0.7 * line);
    targets.push_back({Target::Kind::box, 0.0, at, 90.0, at + 0.1});
    targets.push_back({Target::Kind::box, across, 0.0, across + 0.1, 90.0});
  }
  auto* device_points = upload_points(provider.spatial, points, 835);
  auto* device_targets = upload_targets(provider.spatial, targets, 935);
  for (std::size_t const group_rows : {1U, 4U}) {
    std::vector<std::optional<std::int64_t>> keys;
    for (std::size_t row = 0; row < points.size(); ++row) {
      keys.push_back(static_cast<std::int64_t>(
          (row * 7) % (points.size() / group_rows)));
    }
    auto const column = key_column(keys, ::cudf::type_id::INT64, stream);
    std::uint64_t refined_runs{};
    for (std::uint64_t const k : {1ULL, 5ULL, 40ULL}) {
      auto const groups = oracle(points, keys, targets, k);
      for (std::uint64_t const limit : {1ULL, 10ULL}) {
        for (bool const descending : {false, true}) {
          auto const outcome = run<std::int64_t>(
              provider, device_points, device_targets, column->view(),
              targets.size(), k, limit, descending, {},
              -std::numeric_limits<double>::infinity(), stream, resource);
          verify(outcome.keys, outcome.averages, groups, limit, descending,
                 PointRegionKnnKeyOrder{});
          auto const& telemetry = outcome.telemetry;
          expect(telemetry.branch_bound_used == 1, "refined fixture prunes");
          expect(telemetry.seed_rows + telemetry.refined_seed_rows +
                         telemetry.survivor_rows + telemetry.pruned_rows ==
                     points.size(),
                 "refined seed + survivor + pruned rows reconcile");
          expect(descending || telemetry.refinement_passes == 0,
                 "LOWER certificates are never refined");
          expect(telemetry.groups == points.size() / group_rows &&
                     telemetry.pruned_rows ==
                         group_rows * telemetry.pruned_groups,
                 "refined fixture prunes whole groups");
          if (telemetry.refinement_passes != 0) {
            ++refined_runs;
            expect(telemetry.refinement_passes <= 2 &&
                       telemetry.refined_rows > telemetry.seed_rows &&
                       telemetry.refined_seed_rows != 0 &&
                       telemetry.index_reuse_count ==
                           2 + 2 * telemetry.refinement_passes +
                               (telemetry.survivor_rows != 0 ? 1 : 0),
                   "refinement telemetry");
          }
        }
      }
    }
    expect(refined_runs != 0, "loose certificates trigger refinement");
  }
  cugeo_geometry_cuda_geometry_release(device_targets);
  cugeo_geometry_cuda_geometry_release(device_points);
}

// The refinement rounds at exact AVG ties on the LIMIT boundary: every point
// appears three times (distinct keys), so seeds, refined seeds and survivors
// split tie groups. Also k above the target count (no proved certificate)
// and LIMITs at and beyond the row count.
void refined_branch_and_bound_ties(Provider const& provider,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref resource)
{
  auto const distinct = scattered_points(200, 23);
  std::vector<Point> points;
  for (auto const& point : distinct) {
    for (int copy = 0; copy < 3; ++copy) points.push_back(point);
  }
  std::vector<Target> targets;
  for (int line = 0; line < 30; ++line) {
    auto const at = 3.0 * line + 0.37 * std::sin(1.3 * line);
    auto const across = 3.0 * line + 1.5 + 0.41 * std::cos(0.7 * line);
    targets.push_back({Target::Kind::box, 0.0, at, 90.0, at + 0.1});
    targets.push_back({Target::Kind::box, across, 0.0, across + 0.1, 90.0});
  }
  std::vector<std::optional<std::int64_t>> keys;
  for (std::size_t row = 0; row < points.size(); ++row) {
    keys.push_back(static_cast<std::int64_t>(points.size() - row));
  }
  auto* device_points = upload_points(provider.spatial, points, 836);
  auto* device_targets = upload_targets(provider.spatial, targets, 936);
  auto const column = key_column(keys, ::cudf::type_id::INT64, stream);
  std::uint64_t refined_runs{};
  for (std::uint64_t const k : {1ULL, 5ULL, 40ULL, 61ULL}) {
    auto const groups = oracle(points, keys, targets, k);
    for (std::uint64_t const limit :
         {1ULL, 2ULL, 3ULL, 4ULL, 10ULL, 11ULL, 600ULL, 700ULL}) {
      auto const outcome = run<std::int64_t>(
          provider, device_points, device_targets, column->view(),
          targets.size(), k, limit, true, {},
          -std::numeric_limits<double>::infinity(), stream, resource);
      verify(outcome.keys, outcome.averages, groups, limit, true,
             PointRegionKnnKeyOrder{});
      if (outcome.telemetry.refinement_passes != 0) ++refined_runs;
    }
  }
  expect(refined_runs != 0, "tied fixture triggers refinement");
  cugeo_geometry_cuda_geometry_release(device_targets);
  cugeo_geometry_cuda_geometry_release(device_points);
}

// Wide groups prune on the mean of their rows' certificates, ASC and DESC.
// Group g holds the g-th nearest row, ten rows of the next nearest band and
// one of the twenty farthest rows, so every group has a far row (a loose
// largest UPPER) and a near row (a loose smallest LOWER), and only the mean
// separates the bands. Keys 2000-2004 repeat the rows
// of keys 1000-1004 in the same order, so each ties its twin exactly and only
// the key order separates them at the LIMIT. Two NULL Points (no neighbours)
// leave groups 1013 and 1017 partially proved, so neither is ever pruned;
// group 1019 has a NULL key.
void wide_groups(Provider const& provider, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref resource)
{
  auto const base = scattered_points(240, 41);
  auto const targets = grid_targets();
  auto const nearest = [&](Point const& point) {
    auto best = std::numeric_limits<double>::infinity();
    for (auto const& target : targets) {
      if (target.kind == Target::Kind::box) {
        best = std::min(best, box_distance(point[0], point[1], target));
      }
    }
    return best;
  };
  std::vector<std::size_t> order(base.size());
  for (std::size_t row = 0; row < order.size(); ++row) order[row] = row;
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
    return nearest(base[a]) < nearest(base[b]);
  });
  std::vector<std::int64_t> rank_group(base.size());
  for (std::size_t rank = 0; rank < order.size(); ++rank) {
    auto const band = rank < 20 ? rank : rank >= 220 ? rank - 220
                                                     : (rank - 20) / 10;
    rank_group[order[rank]] = static_cast<std::int64_t>(band);
  }
  std::vector<Point> points;
  std::vector<std::optional<std::int64_t>> keys;
  for (std::size_t row = 0; row < base.size(); ++row) {
    points.push_back(base[row]);
    auto const group = rank_group[row];
    keys.push_back(group == 19 ? std::nullopt
                               : std::optional<std::int64_t>{1000 + group});
  }
  for (std::size_t row = 0; row < base.size(); ++row) {
    if (rank_group[row] < 5) {
      points.push_back(base[row]);
      keys.push_back(2000 + rank_group[row]);
    }
  }
  auto const null_point = std::numeric_limits<double>::quiet_NaN();
  for (std::int64_t const group : {13, 17}) {
    auto const row = static_cast<std::size_t>(
        std::find(rank_group.begin(), rank_group.end(), group) -
        rank_group.begin());
    points[row] = {null_point, null_point};
  }
  auto* device_points = upload_points(provider.spatial, points, 837);
  auto* device_targets = upload_targets(provider.spatial, targets, 937);
  auto const column = key_column(keys, ::cudf::type_id::INT64, stream);
  std::array<std::uint64_t, 2> pruned_runs{};
  for (std::uint64_t const k : {1ULL, 5ULL, 40ULL}) {
    auto const groups = oracle(points, keys, targets, k);
    for (std::uint64_t const limit : {1ULL, 3ULL, 5ULL, 10ULL}) {
      for (auto const& [descending, order] :
           {std::pair{false, PointRegionKnnKeyOrder{false, false}},
            std::pair{false, PointRegionKnnKeyOrder{true, true}},
            std::pair{true, PointRegionKnnKeyOrder{false, false}},
            std::pair{true, PointRegionKnnKeyOrder{true, true}}}) {
        auto const outcome = run<std::int64_t>(
            provider, device_points, device_targets, column->view(),
            targets.size(), k, limit, descending, order,
            -std::numeric_limits<double>::infinity(), stream, resource);
        verify(outcome.keys, outcome.averages, groups, limit, descending,
               order);
        auto const& telemetry = outcome.telemetry;
        expect(telemetry.branch_bound_admitted == 1,
               "wide groups admit branch-and-bound");
        if (telemetry.branch_bound_used == 1) {
          expect(telemetry.seed_rows + telemetry.refined_seed_rows +
                         telemetry.survivor_rows + telemetry.pruned_rows ==
                     points.size(),
                 "wide group rows reconcile");
          expect(telemetry.groups == 25 &&
                     telemetry.pruned_rows == 12 * telemetry.pruned_groups,
                 "wide groups prune whole groups");
        }
        if (telemetry.pruned_rows != 0) ++pruned_runs[descending ? 1 : 0];
      }
    }
  }
  expect(pruned_runs[0] != 0 && pruned_runs[1] != 0,
         "wide groups prune on mean certificates, ASC and DESC");
  cugeo_geometry_cuda_geometry_release(device_targets);
  cugeo_geometry_cuda_geometry_release(device_points);
}

// Repeated FLOAT64 keys (NaN payloads, signed zeros, NULL) take the
// distinct-key path; libcudf grouping must match PostgreSQL float8 equality.
void nan_float_keys(Provider const& provider, ::cuda::stream_ref stream,
                    rmm::device_async_resource_ref resource)
{
  auto const points = scattered_points(120, 5);
  auto const targets = grid_targets();
  auto const quiet = std::numeric_limits<double>::quiet_NaN();
  auto const payload =
      std::bit_cast<double>(std::bit_cast<std::uint64_t>(quiet) | 0x7ULL);
  std::array<std::optional<double>, 8> const pool{
      quiet, payload, -quiet, -0.0, 0.0, 2.5, std::nullopt, -1.0};
  std::vector<std::optional<double>> keys;
  for (std::size_t row = 0; row < points.size(); ++row) {
    keys.push_back(pool[(row * 5) % pool.size()]);
  }
  auto* device_points = upload_points(provider.spatial, points, 811);
  auto* device_targets = upload_targets(provider.spatial, targets, 911);
  auto const column = key_column(keys, ::cudf::type_id::FLOAT64, stream);
  for (std::uint64_t const k : {1ULL, 10ULL}) {
    auto const groups = oracle(points, keys, targets, k);
    expect(groups.size() == 5, "NaN, zero, 2.5, NULL and -1 are five groups");
    for (bool const descending : {false, true}) {
      for (auto const order : {PointRegionKnnKeyOrder{false, false},
                               PointRegionKnnKeyOrder{true, true}}) {
        auto const outcome = run<double>(
            provider, device_points, device_targets, column->view(),
            targets.size(), k, 100, descending, order,
            -std::numeric_limits<double>::infinity(), stream, resource);
        verify(outcome.keys, outcome.averages, groups, 100, descending, order);
        expect(outcome.telemetry.branch_bound_used == 0,
               "repeated keys never prune");
      }
    }
  }
  cugeo_geometry_cuda_geometry_release(device_targets);
  cugeo_geometry_cuda_geometry_release(device_points);
}

// Zero-area polygons (a segment and a collapsed point) are admitted and
// measured as their boundary; LineString targets and Point targets are
// refused with CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, never answered.
void degenerate_targets(Provider const& provider, ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref resource)
{
  auto const points = scattered_points(60, 9);
  std::vector<Target> targets{
      {Target::Kind::box, 10.0, 10.0, 30.0, 10.0},
      {Target::Kind::box, 50.0, 20.0, 50.0, 60.0},
      {Target::Kind::box, 70.0, 70.0, 70.0, 70.0},
      {Target::Kind::box, 20.0, 60.0, 21.0, 61.0}};
  std::vector<std::optional<std::int64_t>> keys;
  for (std::size_t row = 0; row < points.size(); ++row) {
    keys.push_back(static_cast<std::int64_t>(row));
  }
  auto const column = key_column(keys, ::cudf::type_id::INT64, stream);
  auto* device_points = upload_points(provider.spatial, points, 821);
  auto* device_targets = upload_targets(provider.spatial, targets, 921);
  for (std::uint64_t const k : {1ULL, 3ULL}) {
    auto const groups = oracle(points, keys, targets, k);
    for (bool const descending : {false, true}) {
      for (std::uint64_t const limit : {1ULL, 5ULL, 60ULL}) {
        auto const outcome = run<std::int64_t>(
            provider, device_points, device_targets, column->view(),
            targets.size(), k, limit, descending, {},
            -std::numeric_limits<double>::infinity(), stream, resource);
        verify(outcome.keys, outcome.averages, groups, limit, descending,
               PointRegionKnnKeyOrder{});
      }
    }
  }
  cugeo_geometry_cuda_geometry_release(device_targets);

  auto const refused = [&](cugeo_geometry_cuda_geometry* candidate, std::uint64_t rows,
                           char const* subject) {
    for (bool const descending : {false, true}) {
      bool threw{};
      try {
        (void)run<std::int64_t>(provider, device_points, candidate,
                                column->view(), rows, 2, 5, descending, {},
                                -std::numeric_limits<double>::infinity(),
                                stream, resource);
      } catch (StatusError const& error) {
        // The provider admits only Polygon/MultiPolygon targets and reports
        // anything else as unsupported.
        threw = error.status() == CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH;
        std::printf("knn_average_order_test: %s refused with status %d\n",
                    subject, static_cast<int>(error.status()));
      }
      expect(threw, subject);
    }
  };
  auto* lines = upload_targets(
      provider.spatial, {{Target::Kind::line, 0.0, 0.0, 10.0, 10.0},
                         {Target::Kind::line, 40.0, 0.0, 40.0, 30.0}},
      931);
  refused(lines, 2, "LineString targets");
  cugeo_geometry_cuda_geometry_release(lines);
  auto* point_targets =
      upload_points(provider.spatial, {{5.0, 5.0}, {50.0, 50.0}}, 941);
  refused(point_targets, 2, "Point targets");
  cugeo_geometry_cuda_geometry_release(point_targets);
  cugeo_geometry_cuda_geometry_release(device_points);
}

}

int main()
{
  PrimaryContext primary;
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  ::cuda::stream_ref const stream_ref = stream;
  rmm::mr::cuda_memory_resource resource;
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.device_ordinal = 0;
  options.owned_device_bytes = 512ULL << 20U;

  options.host_output_bytes = 16ULL << 20U;
  options.output_rows = 64;
  options.point_tile = 8;
  options.work_per_launch = 1024;
  Provider provider{primary.get()};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  sdk(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &provider.spatial, &diagnostic),
      "create spatial context");
  rmm::device_async_resource_ref const ref{resource};
  order_matrix(provider, stream_ref, ref);
  refined_branch_and_bound(provider, stream_ref, ref);
  refined_branch_and_bound_ties(provider, stream_ref, ref);
  wide_groups(provider, stream_ref, ref);
  nan_float_keys(provider, stream_ref, ref);
  degenerate_targets(provider, stream_ref, ref);
  cugeo_geometry_cuda_context_release(provider.spatial);
  std::printf("knn_average_order_test: ok (%llu checks)\n",
              static_cast<unsigned long long>(checks));
  return 0;
}
