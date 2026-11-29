// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_knn_group_bound.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cuda_status.hpp"
#include "point_region_knn_average_top_k.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_join_source.hpp"
#include "stage_plan/stage_region_index.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/table/table.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

// The kernel's provider calls, each announced to Env::spatial_call (the
// in-process fault injection) before it runs. A fault cannot cross the
// noexcept seam: it is kept and the call reports a device error, so the
// kernel unwinds and releases what it holds; the caller rethrows the fault.
// An unpublished response whose SDK status may decline a fast path
// (fast_path_may_decline), at a one-row page or outside paging for
// CUGEO_GEOMETRY_CUDA_CAPACITY, is recorded by the cugeo_geometry_cudf_status it maps to. The frame runs
// generic after any page-capacity retries only when the failure that ends the
// attempt is a StatusError carrying one of those statuses; a failure of any
// other status is reported whatever was declined before it.
struct Seam final {
  Env* env{};
  PointRegionKnnSpatialOps const* real{};
  std::exception_ptr fault;
  std::uint64_t declined{};

  static constexpr std::uint64_t bit(cugeo_geometry_cudf_status status) noexcept {
    return status >= 0 && status < 64 ? std::uint64_t{1} << status : 0;
  }

  bool enter(char const* subject) noexcept {
    if (fault != nullptr) return false;
    try {
      env->spatial_call(subject);
      return true;
    } catch (...) {
      fault = std::current_exception();
      return false;
    }
  }
  cugeo_geometry_cuda_status observe(cugeo_geometry_cuda_status status, bool capacity_declines, bool published) noexcept {
    if (!published && fast_path_may_decline(status) &&
        (status != CUGEO_GEOMETRY_CUDA_CAPACITY || capacity_declines)) {
      declined |= bit(map_spatial_status(status));
    }
    return status;
  }
  bool declines(cugeo_geometry_cudf_status ended) const noexcept { return (declined & bit(ended)) != 0; }
};

template <class T>
bool published_handle(T) noexcept { return false; }

template <class Handle>
bool published_handle(Handle** output) noexcept {
  return output != nullptr && *output != nullptr;
}

template <auto Member, bool kCapacityDeclines = true>
struct Guarded;

template <class... Args,
          cugeo_geometry_cuda_status (*PointRegionKnnSpatialOps::*Member)(void*, Args...) noexcept,
          bool kCapacityDeclines>
struct Guarded<Member, kCapacityDeclines> final {
  static cugeo_geometry_cuda_status call(void* state, Args... args) noexcept {
    auto& seam = *static_cast<Seam*>(state);
    if (!seam.enter("point-region KNN AVG TopK provider call")) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    auto const status = (seam.real->*Member)(seam.real->state, args...);
    return seam.observe(status, kCapacityDeclines, (published_handle(args) || ...));
  }
};

// Release, cancel and lease-release calls retire resources: never faulted.
template <auto Member>
struct Passed;

template <class R, class... Args, R (*PointRegionKnnSpatialOps::*Member)(void*, Args...) noexcept>
struct Passed<Member> final {
  static R call(void* state, Args... args) noexcept {
    auto& seam = *static_cast<Seam*>(state);
    return (seam.real->*Member)(seam.real->state, args...);
  }
};

// A paged call: CUGEO_GEOMETRY_CUDA_CAPACITY declines only at a one-row page (the kernel
// halves larger pages itself).
template <auto Member>
struct Paged;

template <class Cursor,
          cugeo_geometry_cuda_status (*PointRegionKnnSpatialOps::*Member)(void*, Cursor*, std::uint64_t,
                                                            cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*,
                                                            cugeo_geometry_cuda_diagnostic*) noexcept>
struct Paged<Member> final {
  static cugeo_geometry_cuda_status call(void* state, Cursor* cursor, std::uint64_t capacity,
                           cugeo_geometry_cuda_result** result, cugeo_geometry_cuda_stats* stats,
                           cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    auto& seam = *static_cast<Seam*>(state);
    if (!seam.enter("point-region KNN AVG TopK provider page")) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    auto const status =
        (seam.real->*Member)(seam.real->state, cursor, capacity, result, stats, diagnostic);
    return seam.observe(status, capacity <= 1, published_handle(result));
  }
};

PointRegionKnnSpatialOps guarded_ops(Seam& seam) {
  using Ops = PointRegionKnnSpatialOps;
  Ops ops;
  ops.geometry_info = Guarded<&Ops::geometry_info>::call;
  ops.index_info = Guarded<&Ops::index_info>::call;
  ops.cursor_create = Guarded<&Ops::cursor_create>::call;
  ops.cursor_create_selected_device = Guarded<&Ops::cursor_create_selected_device>::call;
  ops.cursor_release = Passed<&Ops::cursor_release>::call;
  ops.cursor_next = Paged<&Ops::cursor_next>::call;
  ops.cursor_cancel = Passed<&Ops::cursor_cancel>::call;
  ops.cursor_info = Guarded<&Ops::cursor_info>::call;
  ops.cursor_telemetry = Guarded<&Ops::cursor_telemetry>::call;
  ops.upper_cursor_create = Guarded<&Ops::upper_cursor_create>::call;
  ops.upper_cursor_release = Passed<&Ops::upper_cursor_release>::call;
  ops.upper_cursor_next = Paged<&Ops::upper_cursor_next>::call;
  ops.upper_cursor_cancel = Passed<&Ops::upper_cursor_cancel>::call;
  ops.upper_cursor_info = Guarded<&Ops::upper_cursor_info>::call;
  ops.upper_cursor_telemetry = Guarded<&Ops::upper_cursor_telemetry>::call;
  ops.result_release = Passed<&Ops::result_release>::call;
  ops.result_info = Guarded<&Ops::result_info>::call;
  ops.borrow_pairs = Guarded<&Ops::borrow_pairs>::call;
  ops.borrow_upper = Guarded<&Ops::borrow_upper>::call;
  ops.lease_release = Passed<&Ops::lease_release>::call;
  ops.state = &seam;
  return ops;
}

// The stage executor owns the query resource and the primary context for the
// whole execution, so a checked gather needs no references of its own; a
// closure it cannot retire quarantines the context's pending work and is
// kept for the process lifetime (never retried).
cugeo_geometry_cudf_status keep_alive(void*) noexcept { return CUGEO_GEOMETRY_CUDF_SUCCESS; }
cugeo_geometry_cudf_status enter_primary(void* state) noexcept {
  return cuda_status_class(cuCtxPushCurrent(static_cast<Env*>(state)->cuda_context));
}
cugeo_geometry_cudf_status leave_primary(void* state) noexcept {
  CUcontext popped{};
  if (auto const left = cuCtxPopCurrent(&popped); left != CUDA_SUCCESS) {
    return cuda_status_class(left);
  }
  return popped == static_cast<Env*>(state)->cuda_context ? CUGEO_GEOMETRY_CUDF_SUCCESS
                                                          : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}
void quarantine_gather(void* state, CheckedGatherQuarantine*) noexcept {
  auto& env = *static_cast<Env*>(state);
  if (env.quarantine_work != nullptr) env.quarantine_work(env.quarantine_state);
}

bool in_window(std::uint64_t attempt, std::uint64_t first, std::uint64_t count) noexcept {
  return attempt >= first && attempt < first + count;
}

// Test injection (StageRuntimeTestHooks): the attempt is treated as declined.
bool injected_decline() noexcept {
  auto* hooks = stage_runtime_test_hooks();
  if (hooks == nullptr || hooks->knn_top_k_decline_count == 0) return false;
  return in_window(++hooks->knn_top_k_attempts, hooks->knn_top_k_decline_first,
                   hooks->knn_top_k_decline_count);
}

void count_decline(Env& env) noexcept {
  ++env.knn_top_k.kernel_declines;
  if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) ++hooks->knn_top_k_declines;
}

std::optional<cugeo_geometry_cuda_geometry_info> geometry_info(Env& env, cugeo_geometry_cuda_geometry* geometry) {
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  env.spatial_call("inspect KNN AVG TopK geometry");
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, geometry, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "inspect KNN AVG TopK geometry");
  }
  if ((info.identity.hi == 0 && info.identity.lo == 0) || info.provider == 0) {
    return std::nullopt;
  }
  return info;
}

// A per-row geometry covering `relation` row for row.
std::optional<GeometryColumn> covering(Env& env, Frame const& relation, std::size_t expression,
                                       bool left, std::size_t left_fields) {
  auto value = evaluate(env, expression, operand_frame(relation, left, left_fields));
  if (value.kind != Column::Kind::kGeometry || !covers_geometry(relation, value.geometry)) {
    return std::nullopt;
  }
  return value.geometry;
}

// The query frame's Point operand: covering the frame row for row, or a
// per-row geometry, streamed or carried, the frame selects rows of (aligned
// through its row ids), which the caller compacts.
std::optional<GeometryColumn> query_points(Env& env, Frame const& relation, std::size_t expression,
                                           std::size_t left_fields) {
  auto value = evaluate(env, expression, operand_frame(relation, true, left_fields));
  if (value.kind != Column::Kind::kGeometry) return std::nullopt;
  auto const& geometry = value.geometry;
  if (covers_geometry(relation, geometry)) return geometry;
  if (!relation.lineage.empty() || geometry.lineage != 0 || geometry.constant ||
      geometry.unavailable || geometry.handle == nullptr) {
    return std::nullopt;
  }
  return geometry;
}

// Kernel page capacity in pairs: the test override, else the relational
// budget's share (as KNN_JOIN pages), at most every pair of the frame.
std::uint64_t page_capacity(Env& env, std::uint64_t query_rows, std::uint64_t target_rows,
                            std::uint64_t k) {
  constexpr std::uint64_t kMaximum = std::numeric_limits<std::int32_t>::max();
  constexpr std::uint64_t kBytesPerPair = 64;
  auto page = env.knn_join_page_capacity;
  if (page == 0) {
    page = env.relational_budget_bytes == 0 ? kMaximum
                                            : env.relational_budget_bytes / 4 / kBytesPerPair;
  }
  auto const nearest = std::min(k, target_rows);
  auto const bound = nearest != 0 && query_rows > kMaximum / nearest ? kMaximum
                                                                     : query_rows * nearest;
  return std::clamp<std::uint64_t>(std::min(page, bound), 1, kMaximum);
}

bool profile_enabled() noexcept {
  auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// The index `targets` holds over `regions` (the region operand of `target`,
// whose geometry identity is `identity`): the one the stage prepared for this
// target frame and geometry, else one prepared now, replacing any other.
// nullopt when the preparation declined as the kernel's provider calls do
// (fast_path_may_decline, nothing published); `prepare_ms` is the
// preparation's interval when `timed`.
std::optional<cugeo_geometry_cuda_index*> target_index(Env& env, RegionIndex& targets, Frame const& target,
                                         GeometryColumn const& regions,
                                         cugeo_geometry_cuda_geometry_identity const& identity, bool timed,
                                         double& prepare_ms) {
  if (targets.prepared() &&
      (targets.frame() != &target || targets.empty() ||
       targets.info().key_version_hi != identity.hi ||
       targets.info().key_version_lo != identity.lo)) {
    targets.reset();
  }
  if (targets.prepared()) return targets.index();
  if (timed) require_cuda(cudaStreamSynchronize(env.stream.get()), "retire KNN AVG TopK frame");
  auto const started = std::chrono::steady_clock::now();
  try {
    targets.prepare(env, target, regions, "KNN AVG TopK target", std::nullopt,
                    IndexSharing::kPrivate);
  } catch (StatusError const&) {
    auto const failure = targets.failure();
    targets.reset();
    if (failure.status == CUGEO_GEOMETRY_CUDA_SUCCESS || failure.published ||
        !fast_path_may_decline(failure.status)) {
      throw;
    }
    return std::nullopt;
  } catch (...) {
    targets.reset();
    throw;
  }
  ++env.knn_top_k.index_preparations;
  if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) {
    ++hooks->knn_top_k_index_preparations;
  }
  if (timed) {
    require_cuda(cudaStreamSynchronize(env.stream.get()), "retire KNN AVG TopK target index");
    prepare_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
  }
  if (targets.empty()) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN AVG TopK target index");
  return targets.index();
}

void print_profile(PointRegionKnnAverageTopKRequest const& request,
                   PointRegionKnnAverageTopKTelemetry const& t, double index_prepare_ms) {
  std::fprintf(stderr,
               "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"knn_top_k_fast\","
               "\"query_rows\":%llu,\"k\":%llu,\"branch_bound_used\":%llu,"
               "\"seed_rows\":%llu,\"refinement_passes\":%llu,\"refined_rows\":%llu,"
               "\"refined_seed_rows\":%llu,\"survivor_rows\":%llu,\"pruned_rows\":%llu,"
               "\"groups\":%llu,\"pruned_groups\":%llu,"
               "\"exact_query_rows\":%llu,\"pruning_threshold\":%.17g,"
               "\"index_prepare_ms\":%.3f,\"group_state_ms\":%.3f,\"certificate_ms\":%.3f,"
               "\"exact_ms\":%.3f,\"finalize_ms\":%.3f}\n",
               static_cast<unsigned long long>(request.query_rows),
               static_cast<unsigned long long>(request.k),
               static_cast<unsigned long long>(t.branch_bound_used),
               static_cast<unsigned long long>(t.seed_rows),
               static_cast<unsigned long long>(t.refinement_passes),
               static_cast<unsigned long long>(t.refined_rows),
               static_cast<unsigned long long>(t.refined_seed_rows),
               static_cast<unsigned long long>(t.survivor_rows),
               static_cast<unsigned long long>(t.pruned_rows),
               static_cast<unsigned long long>(t.groups),
               static_cast<unsigned long long>(t.pruned_groups),
               static_cast<unsigned long long>(t.exact_query_rows), t.pruning_threshold,
               index_prepare_ms, t.group_state_ms, t.certificate_ms, t.exact_ms,
               t.finalize_ms);
  std::fflush(stderr);
}

}

std::optional<Frame> knn_group_bound_fast(Env& env, KnnGroupBoundFacts const& facts,
                                    Frame const& query, Frame const& target,
                                    RegionIndex& targets, double pruning_floor,
                                    PointRegionKnnPairs* pairs) {
  if (has_deferred_errors(query) || has_deferred_errors(target)) return std::nullopt;
  auto const& knn = facts.knn;
  auto points = query_points(env, query, knn.query, knn.left_fields);
  auto const regions = covering(env, target, knn.target, false, knn.left_fields);
  constexpr auto kRegionMask = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  if (!points.has_value() || !regions.has_value() ||
      (points->family_mask & ~std::uint32_t{CUGEO_GEOMETRY_CUDF_FAMILY_POINT}) != 0 ||
      regions->kind != CUGEO_GEOMETRY_CUDA_REGION || regions->family_mask == 0 ||
      (regions->family_mask & ~std::uint32_t{kRegionMask}) != 0 || regions->rows == 0) {
    return std::nullopt;
  }
  // The group keys in TopK tie order, aligned with the query rows.
  std::vector<ColumnPtr> keep;
  std::vector<::cudf::column_view> keys;
  for (auto const ordinal : facts.tie_query_fields) {
    auto const column = semantic_field(env, query, ordinal);
    if (column.kind == Column::Kind::kGeometry) return std::nullopt;
    keep.emplace_back();
    keys.push_back(as_column(env, column, query.rows, keep.back()));
  }
  if (query.rows == 0) {
    if (!point_geometry(*points)) return std::nullopt;
    return empty_relation(env, facts.top_k);
  }
  auto operand = point_operand_or_decline(env, *points, query);
  if (!operand.has_value()) return std::nullopt;
  points = std::move(*operand);
  // A selection of the geometry's rows: its Points in frame order, so query
  // position = frame row as the group keys are aligned (a positional
  // operand's already are).
  std::optional<PointDomain> compacted;
  if (!points->positional && !covers_geometry(query, *points)) {
    auto const source = geometry_info(env, points->handle);
    if (!source.has_value()) return std::nullopt;
    compacted = point_domain(env, query, *points, source->identity, DomainShape::kFrameOrder);
    if (compacted->compacted == nullptr ||
        compacted->rows != static_cast<std::uint64_t>(query.rows)) {
      return std::nullopt;
    }
    points->handle = compacted->geometry;
    points->rows = compacted->rows;
  }
  auto const query_info = geometry_info(env, points->handle);
  auto const target_info = geometry_info(env, regions->handle);
  if (!query_info.has_value() || !target_info.has_value() ||
      query_info->provider != target_info->provider) {
    return std::nullopt;
  }
  if (injected_decline()) {
    count_decline(env);
    return std::nullopt;
  }
  auto const profile = profile_enabled();
  double index_prepare_ms{};
  auto const index = target_index(env, targets, target, *regions, target_info->identity, profile,
                                  index_prepare_ms);
  if (!index.has_value()) {
    count_decline(env);
    return std::nullopt;
  }

  std::vector<PointRegionKnnKeyOrder> orders;
  for (auto const& key : facts.tie_orders) orders.push_back({key.descending, key.nulls_first});
  ::cudf::table_view const key_table{keys};
  auto const query_rows = static_cast<std::uint64_t>(query.rows);
  PointRegionKnnAverageTopKRequest request;
  request.spatial_context = env.spatial;
  request.query_points = points->handle;
  request.target_regions = regions->handle;
  request.target_index = *index;
  request.query_group_keys = &key_table;
  request.group_key_arity = static_cast<std::uint32_t>(keys.size());
  request.query_rows = query_rows;
  request.target_rows = regions->rows;
  request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
  request.k = knn.k;
  request.page_capacity = page_capacity(env, query_rows, regions->rows, knn.k);
  request.limit = facts.limit;
  request.query_domain = {query_info->identity.hi, query_info->identity.lo};
  request.target_domain = {target_info->identity.hi, target_info->identity.lo};
  request.cuda_context = env.cuda_context;
  request.device_ordinal = env.device_ordinal;
  request.provider = query_info->provider;
  request.pruning_floor = pruning_floor;
  request.aggregate = facts.aggregate_kind == AggregateKind::kMax
                          ? PointRegionKnnAggregate::maximum
                      : facts.aggregate_kind == AggregateKind::kMin
                          ? PointRegionKnnAggregate::minimum
                          : PointRegionKnnAggregate::average;
  request.ordered_average = facts.ordered_average;
  request.average_descending = facts.average_descending;
  request.key_orders = orders;
  // Per-call temporaries come from the stage's scratch resource, which
  // already reuses freed blocks.
  rmm::device_async_resource_ref const scratch = env.mr;
  request.scratch_resource = &scratch;
  request.collect_timing = profile;
  request.exact_pairs = pairs;

  Seam seam{&env, &real_point_region_knn_spatial_ops(), nullptr, 0};
  auto const ops = guarded_ops(seam);
  CheckedGatherLifetimeOps const lifetime{keep_alive,        keep_alive,    keep_alive,
                                          keep_alive,        enter_primary, leave_primary,
                                          quarantine_gather, &env,          &env,
                                          &env};
  std::unique_ptr<::cudf::table> table;
  try {
    auto const& retained = env.retained_leases.quarantine;
    auto result = execute_point_region_knn_average_top_k(request, env.stream, env.mr, lifetime,
                                                          {retained.take, retained.state}, ops);
    if (profile) print_profile(request, result.telemetry(), index_prepare_ms);
    table = result.release_table();
  } catch (StatusError const& error) {
    if (seam.fault != nullptr) std::rethrow_exception(seam.fault);
    if (!seam.declines(error.status())) throw;
    count_decline(env);
    return std::nullopt;
  } catch (...) {
    if (seam.fault != nullptr) std::rethrow_exception(seam.fault);
    throw;
  }
  if (seam.fault != nullptr) std::rethrow_exception(seam.fault);
  if (table == nullptr || table->num_columns() != static_cast<::cudf::size_type>(keys.size() + 1) ||
      static_cast<std::uint64_t>(table->num_rows()) > facts.limit) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN AVG TopK kernel result");
  }
  auto const rows = table->num_rows();
  std::vector<ColumnPtr> columns;
  for (auto& column : table->release()) columns.emplace_back(column.release());
  Frame output;
  output.rows = rows;
  output.row_ids = dense_row_ids(env, 0, rows);
  for (auto const column : facts.output_columns) {
    Column value;
    value.kind = Column::Kind::kValue;
    value.owned = columns.at(column);
    value.view = value.owned->view();
    output.columns.push_back(std::move(value));
  }
  return output;
}

void share_group_bound_targets(Env& env, KnnGroupBoundFacts const& facts, Frame const& target,
                               RegionIndex& targets) {
  if (!targets.prepared() || targets.empty() || targets.frame() != &target) return;
  auto const regions = covering(env, target, facts.knn.target, false, facts.knn.left_fields);
  if (regions.has_value()) targets.share(env, *regions);
}

}
