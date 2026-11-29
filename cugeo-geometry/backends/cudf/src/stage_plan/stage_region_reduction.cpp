// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns SPATIAL_JOIN's region reduction (stage_region_reduction.hpp).

#include "stage_plan/stage_region_reduction.hpp"

#include "api_boundary.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_aggregate.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_region_index.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

static_assert(kRegionReductionAccumulators == CUGEO_GEOMETRY_CUDA_POINT_REGION_MAX_ACCUMULATORS);

namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

cugeo_geometry_cuda_geometry_identity geometry_identity(Env& env, cugeo_geometry_cuda_geometry* geometry,
                                          char const* subject) {
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  env.spatial_call(subject);
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, geometry, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, subject);
  return info.identity;
}

cugeo_geometry_cudf_identity domain_of(cugeo_geometry_cuda_geometry_identity const& identity) noexcept {
  return cugeo_geometry_cudf_identity{identity.hi, identity.lo};
}

bool profile_enabled() noexcept {
  auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

bool in_window(std::uint64_t attempt, std::uint64_t first, std::uint64_t count) noexcept {
  return attempt >= first && attempt < first + count;
}

// The reduction's provider seam: an injected attempt declines exactly as
// cugeo-geometry-cuda's signed-overflow admission does (no result, CUGEO_GEOMETRY_CUDA_CAPACITY).
cugeo_geometry_cuda_status declining_reduce(void*, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
                              cugeo_geometry_cuda_index* index,
                              cugeo_geometry_cuda_cuda_point_region_reduction_desc const* request,
                              cugeo_geometry_cuda_result** result,
                              cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry,
                              cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
  auto* hooks = stage_runtime_test_hooks();
  if (hooks != nullptr && hooks->region_reduction_decline_count != 0 &&
      in_window(++hooks->region_reduction_attempts, hooks->region_reduction_decline_first,
                hooks->region_reduction_decline_count)) {
    if (result != nullptr) *result = nullptr;
    if (telemetry != nullptr) {
      telemetry->decline_reason = CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_SUM_OVERFLOW;
    }
    return CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  auto const& real = real_prepared_point_region_count_spatial_ops();
  return real.reduce(real.state, context, points, index, request, result, telemetry, stats,
                     diagnostic);
}

PreparedPointRegionCountSpatialOps reduction_ops() noexcept {
  auto ops = real_prepared_point_region_count_spatial_ops();
  auto* hooks = stage_runtime_test_hooks();
  if (hooks != nullptr && hooks->region_reduction_decline_count != 0) {
    ops.reduce = declining_reduce;
  }
  return ops;
}

// Test injection: the whole run is DEFAULT's.
bool injected_decline() noexcept {
  auto* hooks = stage_runtime_test_hooks();
  if (hooks == nullptr || hooks->region_reduction_run_decline_count == 0) return false;
  return in_window(++hooks->region_reduction_run_attempts,
                   hooks->region_reduction_run_decline_first,
                   hooks->region_reduction_run_decline_count);
}

GroupedSpatialAggregateInjection index_injection() noexcept {
  GroupedSpatialAggregateInjection injection;
  injection.index_capacity = [](void*) noexcept {
    auto* hooks = stage_runtime_test_hooks();
    return hooks != nullptr && hooks->region_reduction_index_capacity;
  };
  return injection;
}

GroupedSpatialAggregate kind_of(ReducedAggregate const& form, std::uint32_t& arguments) {
  using Kind = ReducedAggregate::Kind;
  GroupedSpatialAggregate kind;
  switch (form.kind) {
    case Kind::kCountRows: kind.kind = GroupedSpatialAggregateKind::kCountRows; break;
    case Kind::kCountValid: kind.kind = GroupedSpatialAggregateKind::kCountValid; break;
    case Kind::kExact:
      kind.kind = GroupedSpatialAggregateKind::kAverageDecimal;
      kind.decimal_precision = form.precision;
      kind.decimal_scale = form.scale;
      break;
    case Kind::kAverageMicroseconds:
      kind.kind = GroupedSpatialAggregateKind::kAverageDurationMicroseconds;
      break;
  }
  if (form.argument != ReducedAggregate::Argument::kNone) kind.argument_column = arguments++;
  return kind;
}

// The reduction's argument column of `form` over the Point frame, or none
// (the run is DEFAULT's).
std::optional<Column> argument_column(Env& env, ReducedAggregate const& form,
                                      Frame const& points) {
  auto value = resolved(env, evaluate(env, form.expression, points));
  if (value.kind != Column::Kind::kValue || value.view.size() != points.rows) return std::nullopt;
  auto const as_decimal64 = [](::cudf::column_view bits) {
    return ::cudf::column_view{::cudf::data_type{::cudf::type_id::DECIMAL64, 0}, bits.size(),
                             bits.head<void>(), bits.null_mask(), bits.null_count(),
                             bits.offset()};
  };
  using Argument = ReducedAggregate::Argument;
  switch (form.argument) {
    case Argument::kAsIs:
      return value;
    case Argument::kInt64Bits:
      value.view = as_decimal64(value.view);
      return value;
    case Argument::kInt32: {
      auto wide =
          ::cudf::cast(value.view, ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
      value.owned = ColumnPtr(wide.release());
      value.view = as_decimal64(value.owned->view());
      return value;
    }
    case Argument::kNone:
      break;
  }
  return std::nullopt;
}

}

// The region frame, decided once per frame.
struct RegionReduction::Regions final {
  GeometryColumn geometry;
  cugeo_geometry_cudf_identity identity{};
  cugeo::geometry::cuda::result selection;
  // Region geometry row -> frame position (INT32); null when frame row i
  // is geometry row i.
  ColumnPtr positions;
  // A prepared geometry object's index over a frame dense over its
  // geometry (leased, or prepared and retained), which the reductions
  // borrow; unprepared otherwise.
  RegionIndex shared;
};

RegionReduction::RegionReduction(StagePlan const& plan, std::size_t stage,
                                 RegionReductionFacts facts)
    : plan_(plan), stage_(stage), facts_(std::move(facts)) {
  auto const& join = plan.relations()[plan.spatial_join(stage).join];
  left_fields_ = plan.relations()[join.input].field_count;
  std::uint32_t arguments = 0;
  for (auto const& form : facts_.aggregates) kinds_.push_back(kind_of(form, arguments));
}

RegionReduction::~RegionReduction() = default;

void RegionReduction::release_region() noexcept {
  retire_reducer();
  regions_.reset();
  decided_ = nullptr;
  index_declined_ = false;
}

void RegionReduction::retire_reducer() noexcept {
  if (reducer_ == nullptr) return;
  auto const& telemetry = reducer_->telemetry();
  retired_.index_prepare_ms += telemetry.index_prepare_ms;
  retired_.reduction_ms += telemetry.reduction_ms;
  retired_.prepared_reduction_uses += telemetry.prepared_reduction_uses;
  retired_.prepared_reduction_declines += telemetry.prepared_reduction_declines;
  retired_.matched_pairs += telemetry.matched_pairs;
  retired_.point_order_pages += telemetry.point_order_pages;
  retired_.point_order_declines += telemetry.point_order_declines;
  reducer_.reset();
}

std::unique_ptr<RegionReduction::Regions> RegionReduction::decide_regions(
    Env& env, Frame const& regions) const {
  auto const value = evaluate(env, facts_.region_operand,
                              operand_frame(regions, !facts_.point_left, left_fields_));
  auto const& geometry = value.geometry;
  if (value.kind != Column::Kind::kGeometry || !region_family(geometry) || geometry.constant ||
      geometry.unavailable || geometry.lineage != 0 || geometry.carried != nullptr ||
      geometry.handle == nullptr || !regions.lineage.empty() || regions.rows == 0 ||
      geometry.rows > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max())) {
    return nullptr;
  }
  auto decided = std::make_unique<Regions>();
  decided->geometry = geometry;
  if (!covers_geometry(regions, geometry)) {
    // A subset (or reordering) of the geometry rows: index only those, and
    // map the reduction's region rows back to frame positions.
    auto const rows = geometry_rows(env, regions, geometry);
    auto const distinct =
        ::cudf::distinct(::cudf::table_view{{rows->view()}}, {0}, ::cudf::duplicate_keep_option::KEEP_ANY,
                       ::cudf::null_equality::EQUAL, ::cudf::nan_equality::ALL_EQUAL, env.stream,
                       env.mr)
            ->num_rows();
    if (distinct != regions.rows) return nullptr;
    auto const ids =
        ::cudf::cast(rows->view(), ::cudf::data_type{::cudf::type_id::UINT64}, env.stream, env.mr);
    cugeo_geometry_cuda_cuda_row_selection_desc request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_row_selection_desc);
    request.count = static_cast<std::uint64_t>(ids->size());
    request.rows = ids->view().data<std::uint64_t>();
    request.rows_bytes = request.count * sizeof(std::uint64_t);
    request.cuda_context = env.cuda_context;
    request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
    request.device_ordinal = env.device_ordinal;
    cugeo_geometry_cuda_result* mask{};
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    env.spatial_call("select reduced region rows");
    auto const status = cugeo_geometry_cuda_region_selection_create_device(env.spatial, geometry.handle,
                                                             &request, &mask, nullptr, &diagnostic);
    decided->selection.reset(mask);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "select reduced region rows");
    auto target = constant_column(::cudf::data_type{::cudf::type_id::INT32},
                                  static_cast<std::uint32_t>(-1),
                                  static_cast<::cudf::size_type>(geometry.rows), env.stream, env.mr);
    auto const sequence = row_positions(env, regions.rows);
    auto scattered = ::cudf::scatter(::cudf::table_view{{sequence->view()}}, rows->view(),
                                   ::cudf::table_view{{target->view()}}, env.stream, env.mr);
    decided->positions = ColumnPtr(std::move(scattered->release().front()).release());
  }
  if (decided->positions == nullptr && geometry.prepared != nullptr &&
      geometry.prepared->geometry() == geometry.handle) {
    decided->shared.prepare(env, regions, geometry, "region reduction");
  }
  decided->identity =
      domain_of(geometry_identity(env, geometry.handle, "inspect reduced region geometry"));
  return decided;
}

bool RegionReduction::run(Env& env, Frame const& left, Frame const& right, SpatialJoinState& join,
                          AggregateState& aggregate) {
  ++runs_;
  auto const started = std::chrono::steady_clock::now();
  auto* hooks = stage_runtime_test_hooks();
  if (has_deferred_errors(left) || has_deferred_errors(right)) {
    if (hooks != nullptr) ++hooks->region_reduction_declines;
    return false;
  }
  auto const& points = facts_.point_left ? left : right;
  auto const& regions = facts_.point_left ? right : left;
  if (!reduce(env, points, regions, join, aggregate)) {
    if (hooks != nullptr) ++hooks->region_reduction_declines;
    return false;
  }
  if (hooks != nullptr) ++hooks->region_reduction_runs;
  ++reduced_runs_;
  reduced_ms_ +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  return true;
}

bool RegionReduction::reduce(Env& env, Frame const& points, Frame const& regions,
                             SpatialJoinState& join, AggregateState& aggregate) {
  // The Point side's checks first: a join whose Point operand holds regions
  // declines every run before any region work.
  auto const point_frame = operand_frame(points, facts_.point_left, left_fields_);
  auto const point_value = evaluate(env, facts_.point_operand, point_frame);
  auto geometry = point_value.geometry;
  auto const point_only = (geometry.family_mask & ~std::uint32_t{CUGEO_GEOMETRY_CUDF_FAMILY_POINT}) == 0;
  if (point_value.kind != Column::Kind::kGeometry || !point_only || geometry.constant ||
      geometry.unavailable || geometry.lineage != 0 || geometry.handle == nullptr ||
      !points.lineage.empty()) {
    return false;
  }
  if (decided_ != &regions) {
    release_region();
    regions_ = decide_regions(env, regions);
    decided_ = &regions;
  }
  if (regions_ == nullptr || index_declined_ || injected_decline()) return false;
  std::uint32_t radius_valid{};
  std::uint64_t radius_bits{};
  if (facts_.radius != kNone) {
    auto const& op = plan_.operation(plan_.expressions()[facts_.radius].op_index);
    auto const radius = std::bit_cast<double>(op.value_bits);
    if (op.value_valid == 0 || !std::isfinite(radius) || radius < 0) return false;
    radius_valid = 1;
    radius_bits = op.value_bits;
  }
  std::vector<Column> arguments;
  for (auto const& form : facts_.aggregates) {
    if (form.argument == ReducedAggregate::Argument::kNone) continue;
    auto column = argument_column(env, form, point_frame);
    if (!column.has_value()) return false;
    arguments.push_back(std::move(*column));
  }
  auto const& decided = *regions_;
  auto const left_join = plan_.spatial_join(stage_).left_join;
  if (points.rows == 0) {  // no Point row: no pair on either path
    if (left_join) {
      join.mark_matched(env, regions, points,
                        ::cudf::column_view{::cudf::data_type{::cudf::type_id::INT32}, 0, nullptr,
                                          nullptr, 0});
    }
    return true;
  }
  auto operand = point_operand_or_decline(env, geometry, points);
  if (!operand.has_value()) return false;
  geometry = std::move(*operand);

  // The Point domain: the frame's geometry (a positional one is in frame
  // order), or its rows gathered by frame position into a fresh geometry
  // (rows copied exactly, repeats kept).
  cugeo_geometry_cuda_geometry* point_handle = geometry.handle;
  auto point_rows = geometry.rows;
  std::optional<PositionalGeometry> compacted;
  if (!geometry.positional && !covers_geometry(points, geometry)) {
    compacted = gather_positional(env, points, geometry);
    point_handle = compacted->geometry.get();
    point_rows = static_cast<std::uint64_t>(points.rows);
  }
  auto const point_identity =
      domain_of(geometry_identity(env, point_handle, "inspect reduced Points"));

  std::vector<::cudf::column_view> argument_views;
  for (auto const& column : arguments) argument_views.push_back(column.view);
  ::cudf::table_view const argument_table{argument_views};
  GroupedSpatialAggregateRequest request;
  request.spatial_context = env.spatial;
  request.points = point_handle;
  request.regions = decided.geometry.handle;
  request.point_argument_table = argument_views.empty() ? nullptr : &argument_table;
  request.aggregates = kinds_;
  request.point_rows = point_rows;
  request.region_rows = decided.geometry.rows;
  request.point_domain = point_identity;
  request.region_domain = decided.identity;
  request.operation = facts_.operation;
  request.radius_valid = radius_valid;
  request.radius_bits = radius_bits;
  request.region_selection = decided.selection.get();
  request.region_index = decided.shared.index();
  if (reducer_ == nullptr) {
    env.spatial_call("prepare reduced region index");
    auto const& retained = env.retained_leases.quarantine;
    reducer_ = GroupedSpatialAggregateStream::try_create_region_partials(
        request, env.stream, env.mr, {retained.take, retained.state}, reduction_ops(),
        index_injection());
    if (reducer_ == nullptr) {
      index_declined_ = true;
      return false;
    }
  }
  env.spatial_call("reduce region Points");
  auto partials = reducer_->try_reduce_region_partials(request);
  if (!partials.has_value()) return false;

  // The terminal step: region rows -> region frame positions, the LEFT
  // marks, then the partial groups merged by SQL key.
  auto positions = ::cudf::cast(partials->region_rows->view(), ::cudf::data_type{::cudf::type_id::INT32},
                              env.stream, env.mr);
  if (decided.positions != nullptr) {
    auto mapped = ::cudf::gather(::cudf::table_view{{decided.positions->view()}}, positions->view(),
                               ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
    positions = std::move(mapped->release().front());
  }
  if (left_join) join.mark_matched(env, regions, points, positions->view());
  // The SQL keys of the matched region rows only, each over its join row
  // with the Point side NULL (the keys read the region side only): a key
  // that raises on a row no pair reaches raises nowhere, as under DEFAULT.
  auto const matched =
      facts_.point_left ? null_extended_rows(env, points, regions, positions->view(), false)
                        : null_extended_rows(env, regions, points, positions->view(), true);
  auto const keys = aggregate.key_values(env, matched);
  std::vector<::cudf::column_view> key_views;
  for (auto const& key : keys) key_views.push_back(key->view());
  std::vector<::cudf::column_view> states;
  for (std::size_t i = facts_.dropped_count ? 1 : 0; i < partials->states.size(); ++i) {
    states.push_back(partials->states[i]->view());
  }
  aggregate.merge_partials(env, key_views, ::cudf::table_view{states});
  return true;
}

void RegionReduction::profile() noexcept {
  if (!profile_enabled()) return;
  retire_reducer();
  auto const& telemetry = retired_;
  std::fprintf(stderr,
               "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"region_reduction\",\"join_stage\":%zu,"
               "\"aggregate_stage\":%zu,\"runs\":%llu,\"strategy_runs\":%llu,"
               "\"default_runs\":%llu,\"strategy_ms\":%.3f,\"index_prepare_ms\":%.3f,"
               "\"reduction_ms\":%.3f,\"reduction_uses\":%llu,\"reduction_declines\":%llu,"
               "\"matched_pairs\":%llu,\"point_order_pages\":%llu,"
               "\"point_order_declines\":%llu}\n",
               stage_, facts_.aggregate_stage, static_cast<unsigned long long>(runs_),
               static_cast<unsigned long long>(reduced_runs_),
               static_cast<unsigned long long>(runs_ - reduced_runs_), reduced_ms_,
               telemetry.index_prepare_ms, telemetry.reduction_ms,
               static_cast<unsigned long long>(telemetry.prepared_reduction_uses),
               static_cast<unsigned long long>(telemetry.prepared_reduction_declines),
               static_cast<unsigned long long>(telemetry.matched_pairs),
               static_cast<unsigned long long>(telemetry.point_order_pages),
               static_cast<unsigned long long>(telemetry.point_order_declines));
  std::fflush(stderr);
}

}
