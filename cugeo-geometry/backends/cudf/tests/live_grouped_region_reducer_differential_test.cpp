// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "grouped_spatial_aggregate.hpp"
#include "stage_program_builder.hpp"
#include "point_row_geometry.hpp"
#include "stage_plan/stage_values.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cudf::detail;

namespace {

namespace sb = cugeo::geometry::cudf::test::stage_builder;

void driver(CUresult status) { assert(status == CUDA_SUCCESS); }
void runtime(cudaError_t status) { assert(status == cudaSuccess); }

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

constexpr std::int64_t kMicrosecondsPerDay = 86'400'000'000LL;
// 0.75 never equals a distance between points and edges of the 0.5 grid (or
// the 1/64 grid of the random points), so no pair sits on the radius.
constexpr double kRadius = 0.75;
constexpr std::int32_t kSrid = 4326;

struct Rect final {
  double x0, y0, x1, y1;
};
struct Part final {
  Rect outer;
  std::optional<Rect> hole;
};
struct Region final {
  std::uint8_t state{CUGEO_GEOMETRY_CUDA_NONEMPTY};
  std::uint8_t family{3};
  std::vector<Part> parts;
};
struct Point final {
  std::uint8_t state{CUGEO_GEOMETRY_CUDA_NONEMPTY};
  double x{}, y{};
};

enum class Where { kExterior, kBoundary, kInterior };

Where classify(Rect const& r, double x, double y)
{
  if (x < r.x0 || x > r.x1 || y < r.y0 || y > r.y1) return Where::kExterior;
  if (x == r.x0 || x == r.x1 || y == r.y0 || y == r.y1) return Where::kBoundary;
  return Where::kInterior;
}

Where classify(Part const& part, double x, double y)
{
  auto const outer = classify(part.outer, x, y);
  if (outer != Where::kInterior || !part.hole.has_value()) return outer;
  switch (classify(*part.hole, x, y)) {
    case Where::kInterior: return Where::kExterior;
    case Where::kBoundary: return Where::kBoundary;
    case Where::kExterior: return Where::kInterior;
  }
  return Where::kInterior;
}

// Squared Euclidean distance from the Point to the closed Part.
double distance_squared(Part const& part, double x, double y)
{
  if (classify(part, x, y) != Where::kExterior) return 0.0;
  auto const& o = part.outer;
  if (classify(o, x, y) == Where::kExterior) {
    auto const dx = std::max({o.x0 - x, 0.0, x - o.x1});
    auto const dy = std::max({o.y0 - y, 0.0, y - o.y1});
    return dx * dx + dy * dy;
  }
  auto const& h = *part.hole;  // strictly inside the hole
  auto const d = std::min({x - h.x0, h.x1 - x, y - h.y0, h.y1 - y});
  return d * d;
}

// Disjoint MultiPolygon parts allow independent per-part host classification.
bool oracle_pair(Region const& region, Point const& point, std::uint32_t op)
{
  if (region.state != CUGEO_GEOMETRY_CUDA_NONEMPTY || point.state != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
    return false;
  }
  auto best = Where::kExterior;
  auto nearest = std::numeric_limits<double>::infinity();
  for (auto const& part : region.parts) {
    best = std::max(best, classify(part, point.x, point.y));
    nearest = std::min(nearest, distance_squared(part, point.x, point.y));
  }
  switch (op) {
    case CUGEO_GEOMETRY_CUDA_INTERSECTS:
    case CUGEO_GEOMETRY_CUDA_COVERED_BY: return best != Where::kExterior;
    case CUGEO_GEOMETRY_CUDA_WITHIN: return best == Where::kInterior;
    case CUGEO_GEOMETRY_CUDA_DWITHIN: return nearest <= kRadius * kRadius;
    default: assert(false); return false;
  }
}

struct Arguments final {
  std::vector<std::int64_t> count_values, decimal_values, duration_values;
  std::vector<bool> count_valid, decimal_valid, duration_valid;
};

struct Fixture final {
  std::vector<Region> regions;
  std::vector<Point> points;
  Arguments arguments;
};

Fixture make_fixture()
{
  std::mt19937_64 rng{0x5eed'2026'0928ULL};
  auto pick = [&](std::uint64_t n) { return rng() % n; };
  auto half = [&](std::uint64_t lo, std::uint64_t hi) {
    return 0.5 * static_cast<double>(lo + pick(hi - lo + 1));
  };
  Fixture f;
  for (int i = 0; i < 40; ++i) {
    Region region;
    if (i == 7) {
      region.state = CUGEO_GEOMETRY_CUDA_NULL;
    } else if (i == 19 || i == 23) {
      region.state = CUGEO_GEOMETRY_CUDA_EMPTY;
      region.family = i == 19 ? 3 : 6;
    } else if (i % 10 == 5) {
      region = f.regions.back();  // exact duplicate row
    } else if (i % 10 == 8 && f.regions.back().state == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
      region = f.regions.back();  // overlapping shifted copy
      for (auto& part : region.parts) {
        part.outer = {part.outer.x0 + 0.5, part.outer.y0 + 0.5,
                      part.outer.x1 + 0.5, part.outer.y1 + 0.5};
        if (part.hole) {
          part.hole = Rect{part.hole->x0 + 0.5, part.hole->y0 + 0.5,
                           part.hole->x1 + 0.5, part.hole->y1 + 0.5};
        }
      }
    } else {
      auto const x0 = half(0, 20), y0 = half(0, 30);
      auto const side = half(6, 12);
      Part first{{x0, y0, x0 + side, y0 + side}, std::nullopt};
      if (i % 4 == 1 || i % 8 == 2) {
        auto const inset = half(1, 2);
        first.hole = Rect{x0 + inset, y0 + inset, x0 + side - inset,
                          y0 + side - inset};
      }
      region.parts.push_back(first);
      if (i % 4 == 2) {
        region.family = 6;
        auto const gap = half(1, 3), side2 = half(2, 8);
        auto const x2 = x0 + side + gap, y2 = half(0, 30);
        region.parts.push_back({{x2, y2, x2 + side2, y2 + side2}, std::nullopt});
      }
    }
    f.regions.push_back(std::move(region));
  }
  for (int iy = -2; iy <= 43; ++iy) {
    for (int ix = -2; ix <= 43; ++ix) {
      f.points.push_back({CUGEO_GEOMETRY_CUDA_NONEMPTY, 0.5 * ix, 0.5 * iy});
    }
  }
  for (int i = 0; i < 300; ++i) {  // interior points on the 1/64 grid
    f.points.push_back({CUGEO_GEOMETRY_CUDA_NONEMPTY, static_cast<double>(pick(64 * 21)) / 64,
                        static_cast<double>(pick(64 * 21)) / 64});
  }
  for (int i = 0; i < 40; ++i) {
    f.points.push_back({i % 2 == 0 ? std::uint8_t{CUGEO_GEOMETRY_CUDA_NULL}
                                   : std::uint8_t{CUGEO_GEOMETRY_CUDA_EMPTY},
                        0.0, 0.0});
  }
  for (std::size_t i = f.points.size() - 1; i > 0; --i) {
    std::swap(f.points[i], f.points[pick(i + 1)]);
  }
  auto& a = f.arguments;
  for (std::size_t i = 0; i < f.points.size(); ++i) {
    a.count_values.push_back(static_cast<std::int64_t>(pick(1000)));
    a.count_valid.push_back(pick(100) >= 15);
    a.decimal_values.push_back(static_cast<std::int64_t>(pick(1'000'001)) -
                               500'000);
    a.decimal_valid.push_back(pick(100) >= 20);
    a.duration_values.push_back(
        static_cast<std::int64_t>(pick(8 * kMicrosecondsPerDay)) -
        3 * kMicrosecondsPerDay);
    a.duration_valid.push_back(pick(100) >= 10);
  }
  return f;
}

struct RegionBuffers final {
  std::vector<double> coordinates;
  std::vector<std::uint8_t> states, dimensions, families;
  std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
  cugeo_geometry_cuda_geometry_desc desc{};
};

void push_ring(RegionBuffers& b, Rect const& r)
{
  std::array<std::array<double, 2>, 5> const ring{
      {{r.x0, r.y0}, {r.x1, r.y0}, {r.x1, r.y1}, {r.x0, r.y1}, {r.x0, r.y0}}};
  for (auto const& [x, y] : ring) b.coordinates.insert(b.coordinates.end(), {x, y, 0, 0});
  b.ring_coordinates.push_back(b.coordinates.size() / 4);
}

std::unique_ptr<RegionBuffers> region_desc(std::span<Region const> regions,
                                           std::uint64_t identity)
{
  auto b = std::make_unique<RegionBuffers>();
  for (auto const& region : regions) {
    b->states.push_back(region.state);
    b->dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    b->families.push_back(region.family);
    for (auto const& part : region.parts) {
      push_ring(*b, part.outer);
      if (part.hole) push_ring(*b, *part.hole);
      b->part_rings.push_back(b->ring_coordinates.size() - 1);
    }
    b->row_parts.push_back(b->part_rings.size() - 1);
  }
  auto& d = b->desc;
  d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  d.kind = CUGEO_GEOMETRY_CUDA_REGION;
  d.rows = regions.size();
  d.parts = b->part_rings.size() - 1;
  d.rings = b->ring_coordinates.size() - 1;
  d.vertices = b->coordinates.size() / 4;
  d.coordinate_stride_bytes = 32;
  d.coordinates_bytes = b->coordinates.size() * sizeof(double);
  d.states_bytes = d.dimensions_bytes = d.families_bytes = d.rows;
  d.row_parts_bytes = b->row_parts.size() * 8;
  d.part_rings_bytes = b->part_rings.size() * 8;
  d.ring_coordinates_bytes = b->ring_coordinates.size() * 8;
  d.coordinates = b->coordinates.data();
  d.states = b->states.data();
  d.dimensions = b->dimensions.data();
  d.families = b->families.data();
  d.row_parts = b->row_parts.data();
  d.part_rings = b->part_rings.data();
  d.ring_coordinates = b->ring_coordinates.data();
  d.identity.hi = d.identity.assurance_hi = identity;
  d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  d.identity.srid = kSrid;
  return b;
}

cugeo::geometry::cuda::geometry upload_points(cugeo::geometry::cuda::context const& context,
                                     std::span<Point const> points,
                                     std::uint64_t identity)
{
  std::vector<double> coordinates;
  std::vector<std::uint8_t> states, dimensions(points.size(), CUGEO_GEOMETRY_CUDA_XY);
  for (auto const& p : points) {
    coordinates.insert(coordinates.end(), {p.x, p.y, 0, 0});
    states.push_back(p.state);
  }
  auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  d.kind = CUGEO_GEOMETRY_CUDA_POINT;
  d.rows = d.vertices = points.size();
  d.coordinate_stride_bytes = 32;
  d.coordinates_bytes = coordinates.size() * sizeof(double);
  d.states_bytes = d.dimensions_bytes = points.size();
  d.coordinates = coordinates.empty() ? nullptr : coordinates.data();
  d.states = states.empty() ? nullptr : states.data();
  d.dimensions = dimensions.empty() ? nullptr : dimensions.data();
  d.identity.hi = d.identity.assurance_hi = identity;
  d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  d.identity.srid = kSrid;
  return cugeo::geometry::cuda::upload(context, d);
}

std::unique_ptr<::cudf::column> argument_column(
    ::cudf::data_type type, std::span<std::int64_t const> values,
    std::vector<bool> const& valid, std::size_t begin, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto const rows = values.size();
  auto column = ::cudf::make_fixed_width_column(
      type, static_cast<::cudf::size_type>(rows),
      rows == 0 ? ::cudf::mask_state::UNALLOCATED
                : ::cudf::mask_state::UNINITIALIZED,
      stream, resource);
  if (rows == 0) return column;
  std::vector<::cudf::bitmask_type> mask((rows + 31) / 32, 0);
  ::cudf::size_type nulls = 0;
  for (std::size_t i = 0; i < rows; ++i) {
    if (valid[begin + i]) {
      mask[i / 32] |= ::cudf::bitmask_type{1} << (i % 32);
    } else {
      ++nulls;
    }
  }
  auto view = column->mutable_view();
  runtime(cudaMemcpyAsync(view.head<std::int64_t>(), values.data(),
                          rows * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                          stream.get()));
  runtime(cudaMemcpyAsync(view.null_mask(), mask.data(),
                          mask.size() * sizeof(::cudf::bitmask_type),
                          cudaMemcpyHostToDevice, stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  column->set_null_count(nulls);
  return column;
}

struct Accumulator final {
  std::int64_t count_rows{}, count_valid{}, decimal_sum{}, decimal_count{},
      duration_sum{}, duration_count{}, day_sum{};
  bool operator==(Accumulator const&) const = default;
  Accumulator& operator+=(Accumulator const& o)
  {
    count_rows += o.count_rows;
    count_valid += o.count_valid;
    decimal_sum += o.decimal_sum;
    decimal_count += o.decimal_count;
    duration_sum += o.duration_sum;
    duration_count += o.duration_count;
    day_sum += o.day_sum;
    return *this;
  }
};

struct Expected final {
  std::vector<Accumulator> per_region;
  std::uint64_t pairs{};
};

Expected oracle(Fixture const& f, std::uint32_t op,
                std::vector<bool> const& selected)
{
  Expected e;
  e.per_region.resize(f.regions.size());
  auto const& a = f.arguments;
  for (std::size_t r = 0; r < f.regions.size(); ++r) {
    if (!selected[r]) continue;
    auto& acc = e.per_region[r];
    for (std::size_t p = 0; p < f.points.size(); ++p) {
      if (!oracle_pair(f.regions[r], f.points[p], op)) continue;
      ++e.pairs;
      ++acc.count_rows;
      acc.count_valid += a.count_valid[p] ? 1 : 0;
      if (a.decimal_valid[p]) {
        acc.decimal_sum += a.decimal_values[p];
        ++acc.decimal_count;
      }
      if (a.duration_valid[p]) {
        acc.duration_sum += a.duration_values[p];
        ++acc.duration_count;
        acc.day_sum += a.duration_values[p] / kMicrosecondsPerDay;
      }
    }
  }
  return e;
}

struct Environment final {
  cugeo::geometry::cuda::context const& context;
  cugeo_geometry_cuda_geometry* regions{};
  std::uint64_t region_rows{};
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref resource;
};

template <typename T>
std::vector<T> to_host(::cudf::column_view column, ::cuda::stream_ref stream)
{
  std::vector<T> host(static_cast<std::size_t>(column.size()));
  if (!host.empty()) {
    runtime(cudaMemcpyAsync(host.data(),
                            static_cast<T const*>(column.head()) +
                                column.offset(),
                            host.size() * sizeof(T), cudaMemcpyDeviceToHost,
                            stream.get()));
  }
  runtime(cudaStreamSynchronize(stream.get()));
  return host;
}

// Explicit unowned retention keeps the SDK lease and geometry alive until a
// successful release completes the consumer stream, without an Env callback.
void missing_callback_retains_a_live_sdk_lease(Environment const& env) {
  sb::StageProgramBuilder builder;
  auto read = builder.read("points", "rows", {{1, "x", sb::float64(false)}});
  builder.result(read);
  auto const& program = builder.finish();
  cugeo::geometry::cudf::detail::stage::StagePlan plan{program};
  ProgramExecutionSchema schema{std::pmr::new_delete_resource(), program};
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  cugeo::geometry::cudf::detail::stage::Env stage_env{plan, schema, env.stream, env.resource, {},
      cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}};
#pragma GCC diagnostic pop
  stage_env.spatial = env.context.get();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(env.context.get(), &stage_env.cuda_context,
                                                 &stage_env.device_ordinal, &diagnostic), diagnostic);
  std::array<Point, 1> const input{{{CUGEO_GEOMETRY_CUDA_NONEMPTY, 1.0, 2.0}}};
  auto points = upload_points(env.context, input, 0x7f01);
  rmm::device_uvector<std::uint64_t> row{1, env.stream, env.resource};
  runtime(cudaMemsetAsync(row.data(), 0, sizeof(std::uint64_t), env.stream.get()));
  auto gathered = cugeo::geometry::cudf::detail::gather_point_rows(
      env.context.get(), points.get(), row.data(), 1, stage_env.cuda_context,
      stage_env.device_ordinal, env.stream, env.resource, stage_env.retained_leases.quarantine);
  assert(to_host<double>(gathered->view().column(0), env.stream) == std::vector{1.0});
  assert(to_host<double>(gathered->view().column(1), env.stream) == std::vector{2.0});

  auto& retained = cugeo::geometry::cudf_interop::retained_device_leases();
  assert(retained.size() == 0);
  unsigned releases = 0;
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> lease{
      {&releases, [](void* state, cugeo_geometry_cuda_device_lease*, cugeo_geometry_cuda_diagnostic*) noexcept {
        ++*static_cast<unsigned*>(state);
        return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_CAPACITY};
      }}, stage_env.retained_leases.quarantine};
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
  lease.acquire([&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* detail) noexcept {
    return cugeo_geometry_cuda_geometry_borrow_row_states_device(points.get(),
        reinterpret_cast<CUstream>(env.stream.get()), &view, output, detail);
  }, "borrow default-retained row states");
  bool raised = false;
  try {
    lease.release("retain default row states");
  } catch (StatusError const& error) {
    raised = error.status() == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  assert(raised && !lease && releases == 1 && retained.size() == 1);
  points.reset();
  std::array<cugeo_geometry_cuda_row_state, 1> observed{};
  runtime(cudaMemcpyAsync(observed.data(), view.states, sizeof(observed), cudaMemcpyDeviceToHost,
                          env.stream.get()));
  assert(retained.retry() == 0);
  assert(observed[0] == input[0].state);
  lease.release("release an empty owner");
  assert(releases == 1 && retained.retry() == 0);
  std::cout << "PASS absent Env callback preserves live SDK storage through retry\n";
}

std::vector<std::int64_t> int64_state(::cudf::column_view column,
                                      ::cuda::stream_ref stream)
{
  assert(column.type().id() == ::cudf::type_id::INT64);
  assert(column.null_count() == 0);
  return to_host<std::int64_t>(column, stream);
}

// DECIMAL128 coefficients as signed Int64: every oracle sum fits, so the high
// word must be the sign extension of the low word.
std::vector<std::int64_t> decimal_state(::cudf::column_view column,
                                        std::int32_t scale,
                                        ::cuda::stream_ref stream)
{
  assert(column.type().id() == ::cudf::type_id::DECIMAL128);
  assert(column.type().scale() == scale);
  assert(column.null_count() == 0);
  auto const words = to_host<std::array<std::int64_t, 2>>(column, stream);
  std::vector<std::int64_t> values;
  for (auto const& [lo, hi] : words) {
    assert(hi == (lo < 0 ? -1 : 0));
    values.push_back(lo);
  }
  return values;
}

void check_run(Environment const& env, Fixture const& f, std::uint32_t op,
               std::vector<std::size_t> const& chunk_sizes,
               cugeo_geometry_cuda_result* selection, std::vector<bool> const& selected,
               std::uint64_t identity_base)
{
  static std::array<GroupedSpatialAggregate, 4> const aggregates{{
      {GroupedSpatialAggregateKind::kCountRows, 0, 0, 0},
      {GroupedSpatialAggregateKind::kCountValid, 0, 0, 0},
      {GroupedSpatialAggregateKind::kAverageDecimal, 1, 18, 2},
      {GroupedSpatialAggregateKind::kAverageDurationMicroseconds, 2, 0, 0},
  }};
  std::uint64_t quarantined = 0;
  PreparedPointRegionCountLeaseQuarantine const quarantine{
      [](void* state, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept {
        ++*static_cast<std::uint64_t*>(state);
        cugeo::geometry::cudf_interop::retain_device_lease(nullptr, std::move(ticket));
      },
      &quarantined};
  std::unique_ptr<GroupedSpatialAggregateStream> reducer;
  std::map<std::uint64_t, Accumulator> observed;
  std::size_t begin = 0;
  std::uint64_t reductions = 0;
  for (std::size_t chunk = 0; chunk < chunk_sizes.size(); ++chunk) {
    auto const rows = chunk_sizes[chunk];
    std::span<Point const> const slice{f.points.data() + begin, rows};
    auto const identity = identity_base + chunk;
    auto points = upload_points(env.context, slice, identity);
    auto const& a = f.arguments;
    auto const values = [&](std::vector<std::int64_t> const& all) {
      return std::span<std::int64_t const>{all.data() + begin, rows};
    };
    auto counts = argument_column(::cudf::data_type{::cudf::type_id::INT64},
                                  values(a.count_values), a.count_valid, begin,
                                  env.stream, env.resource);
    auto decimals = argument_column(
        ::cudf::data_type{::cudf::type_id::DECIMAL64, -2}, values(a.decimal_values),
        a.decimal_valid, begin, env.stream, env.resource);
    auto durations = argument_column(
        ::cudf::data_type{::cudf::type_id::DURATION_MICROSECONDS},
        values(a.duration_values), a.duration_valid, begin, env.stream,
        env.resource);
    ::cudf::table_view const table{
        {counts->view(), decimals->view(), durations->view()}};

    GroupedSpatialAggregateRequest request;
    request.spatial_context = env.context.get();
    request.points = points.get();
    request.regions = env.regions;
    request.point_argument_table = &table;
    request.aggregates = aggregates;
    request.point_rows = rows;
    request.region_rows = env.region_rows;
    request.point_domain = {identity, 0};
    request.region_domain = {0x5151, 0x7272};
    request.operation = op;
    if (op == CUGEO_GEOMETRY_CUDA_DWITHIN) {
      request.radius_valid = 1;
      request.radius_bits = std::bit_cast<std::uint64_t>(kRadius);
    }
    request.region_selection = selection;
    if (reducer == nullptr) {
      reducer = GroupedSpatialAggregateStream::try_create_region_partials(
          request, env.stream, env.resource, quarantine);
      assert(reducer != nullptr);  // a supported region side never declines
    }
    auto partials = reducer->try_reduce_region_partials(request);
    // Finite radius, four accumulator kinds, exact Int64 sums far below
    // overflow: every chunk is inside the reduction.
    assert(partials.has_value());
    ++reductions;
    auto const region_rows =
        to_host<std::uint64_t>(partials->region_rows->view(), env.stream);
    assert(partials->region_rows->type().id() == ::cudf::type_id::UINT64);
    auto const& s = partials->states;
    assert(s.size() == 7);
    auto const count_rows = int64_state(s[0]->view(), env.stream);
    auto const count_valid = int64_state(s[1]->view(), env.stream);
    auto const decimal_sum = decimal_state(s[2]->view(), -2, env.stream);
    auto const decimal_count = int64_state(s[3]->view(), env.stream);
    auto const duration_sum = decimal_state(s[4]->view(), 0, env.stream);
    auto const duration_count = int64_state(s[5]->view(), env.stream);
    auto const day_sum = decimal_state(s[6]->view(), 0, env.stream);
    std::vector<bool> seen(env.region_rows, false);
    for (std::size_t i = 0; i < region_rows.size(); ++i) {
      auto const row = region_rows[i];
      assert(row < env.region_rows && !seen[row]);
      seen[row] = true;
      assert(count_rows[i] > 0);  // inner semantics: only reached rows
      observed[row] += Accumulator{count_rows[i],     count_valid[i],
                                   decimal_sum[i],    decimal_count[i],
                                   duration_sum[i],   duration_count[i],
                                   day_sum[i]};
    }
    begin += rows;
  }
  assert(begin == f.points.size());

  auto const expected = oracle(f, op, selected);
  std::uint64_t mismatches = 0;
  for (std::size_t r = 0; r < env.region_rows; ++r) {
    auto const& want = expected.per_region[r];
    auto const found = observed.find(r);
    auto const got = found == observed.end() ? Accumulator{} : found->second;
    if (got != want || (want.count_rows == 0) != (found == observed.end())) {
      ++mismatches;
      std::cerr << "op " << op << " chunks " << chunk_sizes.size()
                << " selection " << (selection != nullptr) << " region " << r
                << ": rows " << got.count_rows << "/" << want.count_rows
                << " valid " << got.count_valid << "/" << want.count_valid
                << " dec " << got.decimal_sum << ":" << got.decimal_count
                << "/" << want.decimal_sum << ":" << want.decimal_count
                << " dur " << got.duration_sum << ":" << got.duration_count
                << ":" << got.day_sum << "/" << want.duration_sum << ":"
                << want.duration_count << ":" << want.day_sum << "\n";
    }
  }
  assert(mismatches == 0);
  auto const& telemetry = reducer->telemetry();
  assert(telemetry.prepared_reduction_uses == reductions);
  assert(telemetry.prepared_reduction_uses > 0);
  assert(telemetry.prepared_reduction_declines == 0);
  assert(telemetry.matched_pairs == expected.pairs);
  assert(quarantined == 0);
  std::cout << "op " << op << " chunks " << chunk_sizes.size() << " selection "
            << (selection != nullptr) << ": pairs " << expected.pairs
            << ", regions reached " << observed.size() << "\n";
}

// Host truth of ST_Intersects(literal, region) for the strip literal, which
// covers every y: a region intersects iff some part's outer ring reaches it
// (the outer ring itself then lies in the strip).
std::vector<bool> strip_selection(Fixture const& f, Rect const& strip)
{
  std::vector<bool> selected;
  for (auto const& region : f.regions) {
    bool hit = false;
    if (region.state == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
      for (auto const& part : region.parts) {
        hit = hit || (part.outer.x0 <= strip.x1 && part.outer.x1 >= strip.x0);
      }
    }
    selected.push_back(hit);
  }
  return selected;
}

}

int main()
{
  auto const fixture = make_fixture();
  auto const region_rows = fixture.regions.size();
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.owned_device_bytes = std::uint64_t{512} << 20;

  options.host_output_bytes = std::uint64_t{1} << 20;
  options.output_rows = 1024;
  // A tile far below the Point count exercises multi-tile reduction.
  options.point_tile = 128;
  options.work_per_launch = 128;
  auto context = cugeo::geometry::cuda::create_context(options);
  auto region_buffers = region_desc(fixture.regions, 0x7001);
  auto regions = cugeo::geometry::cuda::upload(context, region_buffers->desc);
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CUcontext primary{};
  std::int32_t ordinal{-1};
  cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(
                          context.get(), &primary, &ordinal, &diagnostic),
                      diagnostic);
  assert(primary != nullptr && ordinal >= 0);
  CurrentContext current(primary);
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  rmm::mr::cuda_memory_resource resource;
  Environment const env{context, regions.get(), region_rows, stream,
                        rmm::device_async_resource_ref{resource}};

  missing_callback_retains_a_live_sdk_lease(env);

  auto const points = fixture.points.size();
  std::vector<std::size_t> const whole{points};
  std::vector<std::size_t> const split{
      1, 700, 0, 333, 999, points - 1 - 700 - 333 - 999};
  std::vector<bool> const all(region_rows, true);
  std::array<std::uint32_t, 4> const operations{CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_WITHIN,
                                                CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_DWITHIN};

  Rect const strip{13.5, -5.0, 40.0, 30.0};
  std::vector<Region> const literal_rows{{CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, {{strip, {}}}}};
  auto literal_buffers = region_desc(literal_rows, 0x7002);
  auto literal = cugeo::geometry::cuda::upload(context, literal_buffers->desc);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
  request.literal_row = 0;
  request.first_row = 0;
  request.row_count = region_rows;
  auto selection =
      cugeo::geometry::cuda::filter_literal_region_intersects(context, literal, regions, request);
  std::vector<std::uint8_t> values(region_rows), validity(region_rows);
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo::geometry::cuda::check(cugeo_geometry_cuda_result_copy_booleans_host(
                          selection.get(), values.data(), validity.data(),
                          region_rows, &diagnostic),
                      diagnostic);
  auto const selected = strip_selection(fixture, strip);
  std::size_t selected_rows = 0, nonempty_rows = 0;
  for (std::size_t r = 0; r < region_rows; ++r) {
    assert(validity[r] != 0 && (values[r] != 0) == selected[r]);
    selected_rows += selected[r] ? 1 : 0;
    nonempty_rows += fixture.regions[r].state == CUGEO_GEOMETRY_CUDA_NONEMPTY ? 1 : 0;
  }
  // The selection must drop some nonempty regions to mean anything.
  assert(selected_rows > 0 && selected_rows < nonempty_rows);
  std::cout << "selection keeps " << selected_rows << " of " << nonempty_rows
            << " nonempty regions\n";

  std::uint64_t identity = 0x10'000;
  for (auto const op : operations) {
    check_run(env, fixture, op, whole, nullptr, all, identity += 0x100);
    check_run(env, fixture, op, split, nullptr, all, identity += 0x100);
    check_run(env, fixture, op, split, selection.get(), selected,
              identity += 0x100);
  }
  std::cout << "live grouped region reducer differential: ok (" << region_rows
            << " regions, " << points << " points)\n";
  return 0;
}
