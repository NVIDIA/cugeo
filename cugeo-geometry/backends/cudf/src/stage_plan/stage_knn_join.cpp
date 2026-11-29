// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_knn_join.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "prepared_point_region_count_consumer.hpp"
#include "provider_lifecycle.hpp"
#include "cugeo/geometry/cudf/native_authority.h"
#include "spatial_status.hpp"
#include "stage_plan/stage_join_rows.hpp"
#include "stage_plan/stage_join_source.hpp"
#include "stage_plan/stage_knn_fill.hpp"
#include "stage_plan/stage_page_end.hpp"
#include "stage_plan/stage_region_index.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/types.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <limits>
#include <memory_resource>
#include <optional>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;
constexpr std::uint64_t kMaximum = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

[[noreturn]] void not_executable(std::size_t stage, std::string const& reason) {
  std::string message = "stage program not executable at run time: stage ";
  message += std::to_string(stage);
  message += " KNN_JOIN: ";
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
}

std::uint64_t saturating_product(std::uint64_t a, std::uint64_t b) noexcept {
  return a != 0 && b > kMaximum / a ? kMaximum : a * b;
}

// SDK row ids (UINT64) minus `offset`, as INT32 positions.
std::unique_ptr<::cudf::column> positions(Env& env, ::cudf::column_view ids, std::uint64_t offset) {
  if (offset == 0) {
    return ::cudf::cast(ids, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
  }
  return offset_ids(ids, offset, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
}

std::unique_ptr<::cudf::column> gather_one(Env& env, ::cudf::column_view values, ::cudf::column_view map) {
  auto gathered = cudf_compat::gather(::cudf::table_view{{values}}, map,
                                      ::cudf::out_of_bounds_policy::DONT_CHECK,
                                      ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                      env.mr, env.mr);
  return std::move(gathered->release().front());
}

// One cursor batch: domain Point positions (INT32), target geometry rows
// (INT32) and exact distances (FLOAT64), in the SDK's order (query row,
// distance, target row in fixed-k mode; partners form a bag in all-minimum mode).
struct Batch final {
  std::unique_ptr<::cudf::column> queries;
  std::unique_ptr<::cudf::column> targets;
  std::unique_ptr<::cudf::column> distances;
};

// The SDK nearest cursor of one run: cancelled unless it reported DONE,
// then released.
class NearestCursor final {
 public:
  NearestCursor(Env& env, PointDomain const& domain, RegionIndex const& regions,
                std::uint64_t k, KnnJoinRegion const& selection)
      : offset_(domain.offset), reusable_lease_(sdk_device_lease(env.retained_leases)) {
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
    request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
    request.first_query = domain.offset;
    request.query_count = domain.rows;
    request.k = k;
    if (selection.all_minimum) {
      request.selection = CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
      if (selection.max_distance.has_value()) {
        request.flags = CUGEO_GEOMETRY_CUDA_NEAREST_HAS_CUTOFF;
        request.max_distance = *selection.max_distance;
      }
    }
    request.expected_query_identity = domain.identity;
    request.expected_region_identity = regions.info().region_identity;
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("create KNN join cursor");
    auto const status = cugeo_geometry_cuda_point_region_nearest_cursor_create(
        env.spatial, domain.geometry, regions.index(), &request, &cursor_, &stats, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || cursor_ == nullptr) {
      throw_spatial_failure(status, diagnostic, "create KNN join cursor");
    }
  }
  NearestCursor(NearestCursor const&) = delete;
  NearestCursor& operator=(NearestCursor const&) = delete;
  ~NearestCursor() {
    if (cursor_ == nullptr) return;
    if (!done_) {
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      (void)cugeo_geometry_cuda_point_region_nearest_cursor_cancel(cursor_, &diagnostic);
    }
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor_);
  }

  // Counts the strategy the cursor's telemetry reports at creation in
  // env.knn_join.strategies.
  void count_strategy(Env& env) {
    auto telemetry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect KNN join cursor telemetry");
    auto const status =
        cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor_, &telemetry, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect KNN join cursor telemetry");
    }
    if (telemetry.candidate_strategy >= env.knn_join.strategies.size()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "unrecognized KNN join cursor strategy");
    }
    ++env.knn_join.strategies[telemetry.candidate_strategy];
  }

  // The next batch of at most `capacity` pairs (possibly empty), or nullopt
  // once the cursor is DONE. A capacity failure that published nothing
  // halves `capacity` and retries while the cursor stays ACTIVE; at one pair
  // it is the SDK's resource error.
  std::optional<Batch> next(Env& env, std::uint64_t& capacity) {
    if (done_) return std::nullopt;
    cugeo::geometry::cuda::result page;
    for (;;) {
      cugeo_geometry_cuda_result* raw{};
      auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      env.spatial_call("advance KNN join cursor");
      auto const status = Env::inject_pair_capacity(&env)
                              ? CUGEO_GEOMETRY_CUDA_CAPACITY
                              : cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor_, capacity, &raw,
                                                                       &stats, &diagnostic);
      page.reset(raw);
      if (status == CUGEO_GEOMETRY_CUDA_CAPACITY && !page) {
        if (capacity > 1 && info(env).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
          capacity = std::max<std::uint64_t>(1, capacity / 2);
          ++env.knn_join.capacity_retries;
          continue;
        }
        throw_spatial_failure(status, diagnostic, "advance KNN join cursor");
      }
      if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "advance KNN join cursor");
      if (!page) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing KNN join page");
      break;
    }
    auto result_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto status = cugeo_geometry_cuda_result_get_info(page.get(), &result_info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || result_info.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS ||
        result_info.length > capacity) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed KNN join page");
    }
    Batch batch;
    if (result_info.length == 0) {
      batch.queries = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
      batch.targets = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
      batch.distances = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::FLOAT64});
    } else {
      auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_nearest_result_view>();
      auto lease = std::move(reusable_lease_);
      env.spatial_call("borrow KNN join pairs");
      lease.acquire(
          [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* lease_diagnostic) noexcept {
            return cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device(
                page.get(), reinterpret_cast<CUstream>(env.stream.get()), &view, output,
                lease_diagnostic);
          },
          "borrow KNN join pairs");
      if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS ||
          view.length != result_info.length || view.query_rows == nullptr ||
          view.target_rows == nullptr || view.distances == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed KNN join pair lease");
      }
      auto const length = static_cast<::cudf::size_type>(view.length);
      ::cudf::column_view const queries{::cudf::data_type{::cudf::type_id::UINT64}, length,
                                      view.query_rows, nullptr, 0};
      ::cudf::column_view const targets{::cudf::data_type{::cudf::type_id::UINT64}, length,
                                      view.target_rows, nullptr, 0};
      ::cudf::column_view const distances{::cudf::data_type{::cudf::type_id::FLOAT64}, length,
                                        view.distances, nullptr, 0};
      batch.queries = positions(env, queries, offset_);
      batch.targets = positions(env, targets, 0);
      batch.distances = std::make_unique<::cudf::column>(distances, env.stream, env.mr);
      // The copies are ordered on the stream; release blocks until it drains.
      lease.release("release KNN join pairs");
      reusable_lease_ = std::move(lease);
    }
    auto const state = info(env);
    if (state.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
      done_ = true;
    } else if (state.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
      throw StatusError(map_spatial_status(state.terminal_status), "terminal KNN join cursor state");
    }
    return batch;
  }

 private:
  cugeo_geometry_cuda_point_region_nearest_cursor_info info(Env& env) {
    auto value = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect KNN join cursor");
    auto const status = cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor_, &value, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "inspect KNN join cursor");
    return value;
  }

  std::uint64_t offset_{};
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> reusable_lease_;
  cugeo_geometry_cuda_point_region_nearest_cursor* cursor_{};
  bool done_{};
};

// The frame positions (INT32, ascending) whose `mask` (BOOL8) is TRUE.
std::unique_ptr<::cudf::column> positions_where(Env& env, ::cudf::column_view mask) {
  ::cudf::numeric_scalar<std::int32_t> zero{0, true, env.stream, env.mr};
  auto const sequence = ::cudf::sequence(mask.size(), zero, env.stream, env.mr);
  auto kept = cudf_compat::apply_retention_mask(::cudf::table_view{{sequence->view()}}, mask,
                                                env.stream, env.mr);
  return std::move(kept->release().front());
}

// The first frame position whose `mask` (BOOL8) is TRUE, if any.
std::optional<::cudf::size_type> first_where(Env& env, ::cudf::column_view mask) {
  auto const at = positions_where(env, mask);
  if (at->size() == 0) return std::nullopt;
  auto const first = ::cudf::get_element(at->view(), 0, env.stream, env.mr);
  return static_cast<::cudf::numeric_scalar<std::int32_t> const&>(*first).value(env.stream);
}

std::int32_t srid_of(Env& env, GeometryColumn const& geometry, char const* subject) {
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call(subject);
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, geometry.handle, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, subject);
  return info.identity.srid;
}

// Pairs at frame-independent positions: query domain positions, target
// positions and distances, one row per pair.
struct Pairs final {
  ColumnPtr queries;
  ColumnPtr targets;
  ColumnPtr distances;
};

}

struct KnnJoinState::Impl final {
  struct Preparation final {
    bool decided{};
    bool no_pairs{};
    RegionIndex targets;
    // The target operand evaluated over `target_frame`, the resident frame
    // every run presents: a computed operand (ST_Centroid, ST_Transform, ...)
    // runs once, not once per query batch. It holds its own references to
    // its geometry, independent of the frame, and is released with the last
    // join state sharing this preparation. `target_rows` pins that frame's
    // row ids, so a later frame at the same address has other ones.
    Frame const* target_frame{};
    std::shared_ptr<::cudf::column> target_rows;
    GeometryColumn target;
    Frame const* absent_frame{};
    // NULL/EMPTY and present positions, shared for the exact target frame.
    ColumnPtr absent_targets;
    ColumnPtr present_targets;
  };
  std::shared_ptr<Preparation> prepared{std::make_shared<Preparation>()};
  StagePlan const& plan;
  std::size_t stage;
  KnnJoinRegion const& region;
  // A repeated target side across pages of one run: the last query domain
  // position kept so far and how many pairs it kept.
  std::optional<std::int32_t> carry_query;
  std::int64_t carry_count{};
  // RANKS_NULL_EMPTY_LAST, per run: the pairs every query row takes
  // (min(k, target rows)), the query rows below `closed` whose pairs are all
  // emitted, and the cursor pairs (INT32 target positions, one column per
  // batch, `open_count` in all) emitted so far for query `closed`, whose
  // pairs may continue in the next batch. The columns are joined once, when
  // the query closes, so a query spanning many batches copies each pair
  // twice.
  std::uint64_t fill_k{};
  ::cudf::size_type closed{};
  std::vector<ColumnPtr> open_targets;
  std::int64_t open_count{};
  // The cursor capacity the last page asked for, kept across runs so a
  // streamed query side does not restart its page growth every chunk (see
  // run: pages grow only for a consumer that may stop early).
  std::uint64_t grown{};
  // Set during run_positions: emit() hands it positions, not pages.
  PositionSink const* positions{};
  // The row-error scope of the LIMIT above the join, or null.
  RowErrorScope* scope{};
  // Per query frame row of the current run: TRUE for a row that raised the
  // run's SRID error (mixed_srids) or a decode's rejection (query_operand),
  // whose pairs emit() drops; null when the run raised none.
  ColumnPtr errored;

  Impl(StagePlan const& p, std::size_t s, KnnJoinRegion const& r, RowErrorScope* errors)
      : plan(p), stage(s), region(r), scope(errors) {}

  GeometryColumn operand(Env& env, std::size_t expression, Frame const& input, bool left) {
    return geometry_of(evaluate(env, expression, operand_frame(input, left, region.left_fields)));
  }

  // The target operand over `right`, evaluated on the preparation's first
  // run. A preparation serves one target frame for its whole life: the
  // stage's resident target, which the runtime keeps for every run, or one
  // partition's frame, whose join state KnnTargetPartitions::add builds and
  // drops within that partition's search. A second frame, at another address
  // or at the same one with other row ids, fails closed.
  GeometryColumn const& target_operand(Env& env, Frame const& right) {
    if (prepared->target_frame == nullptr) {
      prepared->target = operand(env, region.target, right, false);
      prepared->target_frame = &right;
      prepared->target_rows = right.row_ids;
      ++env.knn_join.target_evaluations;
    } else if (prepared->target_frame != &right || prepared->target_rows != right.row_ids) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN join target frame changed");
    }
    return prepared->target;
  }

  static GeometryColumn geometry_of(Column const& value) {
    if (value.kind != Column::Kind::kGeometry) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN join operand is not a geometry");
    }
    return value.geometry;
  }

  // The query operand over `left`. Under a LIMIT, a query row a decode
  // rejected in a field it reads raises when `right` has a row, as
  // PostgreSQL measures it against each target (take_rejected_operands):
  // the error is recorded there and the row's pairs dropped (`errored`).
  // The operand holds it NULL.
  GeometryColumn query_operand(Env& env, Frame const& left, Frame const& right) {
    auto taken = take_rejected_operands(env, region.query,
                                        operand_frame(left, true, region.left_fields),
                                        right.rows != 0);
    if (taken.error.has_value()) {
      if (scope == nullptr) throw *taken.error;
      scope->record(*taken.error);
      errored = ColumnPtr(taken.rows.release());
    }
    return geometry_of(evaluate(env, region.query, taken.frame));
  }

  // Per row of `input`: `rows` (BOOL8 per row of `geometry`, its operand)
  // at the geometry row it reads.
  std::unique_ptr<::cudf::column> per_input_row(Env& env, GeometryColumn const& geometry,
                                              Frame const& input, bool left,
                                              std::unique_ptr<::cudf::column> rows) const {
    auto const frame = operand_frame(input, left, region.left_fields);
    auto const column = values_internal::align_to_relation(env, frame, geometry, std::move(rows));
    std::shared_ptr<::cudf::column> keep;
    auto const view = as_column(env, column, frame.rows, keep);
    return std::make_unique<::cudf::column>(view, env.stream, env.mr);
  }

  // Per row of `input`: whether its operand `geometry` is NULL or EMPTY.
  std::unique_ptr<::cudf::column> absent(Env& env, GeometryColumn const& geometry,
                                       Frame const& input, bool left) const {
    return per_input_row(env, geometry, input, left, values_internal::absent_rows(env, geometry));
  }

  // Per row of `input`: whether PostgreSQL measures its operand `geometry`
  // with ST_Distance: non-NULL, and nonempty unless rank_absent_last (the
  // LATERAL without the eligibility filter).
  std::unique_ptr<::cudf::column> measured(Env& env, GeometryColumn const& geometry,
                                         Frame const& input, bool left) const {
    return per_input_row(env, geometry, input, left,
                         region.rank_absent_last ? values_internal::present_rows(env, geometry)
                                                 : values_internal::nonempty_rows(env, geometry));
  }

  // The cursor's refusal of a query and a target of two SRIDs, as
  // PostgreSQL's ST_Distance raises it: on each measured query row, against
  // the first measured target row, naming the first measured query row's
  // family and that target's. The refusal implies both exist; nullopt when
  // one does not. Sets `errored` to the measured query rows.
  std::optional<StatusError> mixed_srids(Env& env, Frame const& left, Frame const& right,
                                         GeometryColumn const& query,
                                         GeometryColumn const& target) {
    auto queries = measured(env, query, left, true);
    auto const at_query = first_where(env, queries->view());
    auto const at_target = first_where(env, measured(env, target, right, false)->view());
    if (!at_query.has_value() || !at_target.has_value()) return std::nullopt;
    std::uint32_t const families[2]{
        relation_row_family(env, operand_frame(left, true, region.left_fields), query, *at_query),
        relation_row_family(env, operand_frame(right, false, region.left_fields), target,
                            *at_target)};
    std::int32_t const srids[2]{srid_of(env, query, "inspect KNN join queries"),
                                srid_of(env, target, "inspect KNN join targets")};
    errored = errored == nullptr
                  ? ColumnPtr(queries.release())
                  : ColumnPtr(::cudf::binary_operation(errored->view(), queries->view(),
                                                     ::cudf::binary_operator::LOGICAL_OR,
                                                     ::cudf::data_type{::cudf::type_id::BOOL8},
                                                     env.stream, env.mr)
                                  .release());
    return mixed_srid_error("ST_Distance", families, srids);
  }

  // RANKS_NULL_EMPTY_LAST, once per run: the target frame's NULL or EMPTY
  // rows (once per target frame) and the pairs each query row takes.
  void prepare_fill(Env& env, Frame const& right, GeometryColumn const& target) {
    if (prepared->absent_frame != &right) {
      ::cudf::numeric_scalar<std::int32_t> zero{0, true, env.stream, env.mr};
      if (target.null_constant) {
        prepared->absent_targets = ColumnPtr(::cudf::sequence(right.rows, zero, env.stream, env.mr).release());
        prepared->present_targets =
            ColumnPtr(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32}).release());
      } else {
        auto const mask = absent(env, target, right, false);
        auto const present =
            ::cudf::unary_operation(mask->view(), ::cudf::unary_operator::NOT, env.stream, env.mr);
        prepared->absent_targets = ColumnPtr(positions_where(env, mask->view()).release());
        prepared->present_targets = ColumnPtr(positions_where(env, present->view()).release());
      }
      prepared->absent_frame = &right;
    }
    fill_k = std::min<std::uint64_t>(region.k, static_cast<std::uint64_t>(right.rows));
    closed = 0;
    open_targets.clear();
    open_count = 0;
  }

  // `parts` (INT32 without nulls, `rows` in all) as one column, in stream
  // order.
  static ColumnPtr joined(Env& env, std::vector<ColumnPtr> const& parts, std::int64_t rows) {
    auto out = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32},
                                         static_cast<::cudf::size_type>(rows),
                                         ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
    auto* at = out->mutable_view().data<std::int32_t>();
    for (auto const& part : parts) {
      if (part->size() == 0) continue;
      require_cuda(cudaMemcpyAsync(at, part->view().data<std::int32_t>(),
                                   static_cast<std::size_t>(part->size()) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToDevice, env.stream.get()), "KNN open pairs");
      at += part->size();
    }
    return ColumnPtr(out.release());
  }

  // One ranked batch's query positions on the host, in batch row order
  // (ascending, all at least the batch's `begin`); `until`, the last of
  // them; and `closing`, the number of rows whose query is below `until`.
  // The rest stay open.
  struct Boundaries final {
    std::pmr::vector<::cudf::size_type> queries;
    ::cudf::size_type until{};
    ::cudf::size_type closing{};
  };

  // `queries`, a non-empty INT32 column without nulls, read back in one
  // transfer and one stream wait, with no device work or allocation.
  static Boundaries batch_boundaries(Env& env, ::cudf::column_view queries) {
    ++env.knn_join.boundary_searches;
    if (queries.type().id() != ::cudf::type_id::INT32 || queries.has_nulls() ||
        queries.size() == 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN page boundaries");
    }
    Boundaries result;
    result.queries.resize(static_cast<std::size_t>(queries.size()));
    ++env.knn_join.boundary_readbacks;
    env.knn_join.boundary_entries += result.queries.size();
    require_cuda(cudaMemcpyAsync(result.queries.data(), queries.data<std::int32_t>(),
                                 result.queries.size() * sizeof(::cudf::size_type),
                                 cudaMemcpyDeviceToHost, env.stream.get()),
                 "KNN page boundaries");
    require_cuda(cudaStreamSynchronize(env.stream.get()), "KNN page boundaries");
    result.until = result.queries.back();
    result.closing = static_cast<::cudf::size_type>(
        std::lower_bound(result.queries.begin(), result.queries.end(), result.until) -
        result.queries.begin());
    return result;
  }

  // `pairs` in pages of at most `page` rows. False when the sink stopped.
  bool emit_paged(Env& env, Frame const& left, Frame const& right, Pairs const& pairs,
                  std::uint64_t page, PageSink const& sink, bool& emitted) const {
    auto const total = pairs.queries->size();
    if (total == 0) return true;
    emitted = true;
    auto const step =
        static_cast<::cudf::size_type>(std::min<std::uint64_t>(page, static_cast<std::uint64_t>(total)));
    for (::cudf::size_type begin = 0, end = 0; begin < total; begin = end) {
      end = page_end(begin, step, total);
      auto slice = [&](ColumnPtr const& column) {
        if (step == total) return column;
        return std::make_shared<::cudf::column>(::cudf::slice(column->view(), {begin, end}).front(),
                                              env.stream, env.mr);
      };
      if (!emit(env, left, right, slice(pairs.queries), slice(pairs.targets),
                slice(pairs.distances), sink)) {
        return false;
      }
    }
    return true;
  }

  // Emits a cursor batch (query-major; null for none) and, under
  // RANKS_NULL_EMPTY_LAST, the NULL-distance pairs of every query row in
  // [closed, until), each query's after its cursor pairs and before the next
  // query's, so the pairs stay query-major across pages. `until` is the
  // batch's last query, or the query frame's rows without a batch; every
  // batch query is at least `closed`, and the batch pairs of query `until`
  // follow and stay open. Pages hold at most `page` pairs. One host wait per
  // batch, its boundary readback, and none without one; the pages' consumers
  // may wait. False when the sink stopped.
  bool emit_ranked(Env& env, Frame const& left, Frame const& right, Pairs const* batch,
                   std::uint64_t page, PageSink const& sink, bool& emitted) {
    if (!region.rank_absent_last) {
      return batch == nullptr || emit_paged(env, left, right, *batch, page, sink, emitted);
    }
    Boundaries bounds;
    if (batch != nullptr) {
      ++env.knn_join.ranked_batches;
      bounds = batch_boundaries(env, batch->queries->view());
    }
    auto const begin = closed;
    auto const until = batch == nullptr ? left.rows : bounds.until;
    closed = std::max(closed, until);
    auto const batch_rows = batch == nullptr ? 0 : batch->queries->size();
    auto const closing = batch == nullptr ? 0 : bounds.closing;
    auto const earlier = open_count;
    auto const empty_int32 = ::cudf::column_view{::cudf::data_type{::cudf::type_id::INT32}, 0, nullptr,
                                               nullptr, 0};
    auto const empty_float64 =
        ::cudf::column_view{::cudf::data_type{::cudf::type_id::FLOAT64}, 0, nullptr, nullptr, 0};
    // Query `until`'s cursor pairs so far: the open ones too while the batch
    // continues query `begin`.
    auto const keep_open = [&] {
      if (begin < until) {
        open_targets.clear();
        open_count = 0;
      }
      if (closing == batch_rows) return;
      open_targets.push_back(std::make_shared<::cudf::column>(
          ::cudf::slice(batch->targets->view(), {closing, batch_rows}).front(), env.stream, env.mr));
      open_count += batch_rows - closing;
    };
    auto const fill = static_cast<std::int64_t>(fill_k);
    // The places of queries [begin, until) not yet emitted.
    auto const places = begin < until ? std::int64_t{until - begin} * fill - earlier : 0;
    // Every query in [begin, until) already has fill_k cursor pairs.
    if (places == closing) {
      keep_open();
      return batch == nullptr || emit_paged(env, left, right, *batch, page, sink, emitted);
    }
    auto const prefix = [&](ColumnPtr const& column) {
      return ::cudf::slice(column->view(), {0, closing}).front();
    };
    auto const earlier_targets = joined(env, open_targets, earlier);
    RankedRows const rows{begin,
                          fill,
                          earlier,
                          batch == nullptr ? empty_int32 : prefix(batch->queries),
                          batch == nullptr ? empty_int32 : prefix(batch->targets),
                          batch == nullptr ? empty_float64 : prefix(batch->distances),
                          earlier_targets->view(),
                          prepared->absent_targets->view(),
                          prepared->present_targets->view()};
    auto const paired = paired_ranks(rows, env.stream, env.mr);
    // Batch row i of query q sits at place (q - begin) * fill_k + (its rank
    // among q's batch rows), counted from query begin's first unemitted
    // pair: query begin's places start after its `earlier` emitted pairs.
    ::cudf::size_type next = 0;
    ::cudf::size_type run = 0;
    auto const place = [&](::cudf::size_type row) {
      auto const query = bounds.queries[static_cast<std::size_t>(row)];
      if (row == 0 || bounds.queries[static_cast<std::size_t>(row) - 1] != query) run = row;
      auto const start = query == begin ? 0 : std::int64_t{query - begin} * fill - earlier;
      return start + (row - run);
    };
    auto const step = static_cast<std::int64_t>(page);
    for (std::int64_t first = 0; first < places; first += step) {
      auto const count = static_cast<::cudf::size_type>(std::min(step, places - first));
      auto const from = next;
      while (next < closing && place(next) < first + count) ++next;
      auto columns =
          ranked_rows(rows, paired, first, count, next - from, env.stream, env.mr)->release();
      emitted = true;
      if (!emit(env, left, right, ColumnPtr(columns[0].release()), ColumnPtr(columns[1].release()),
                ColumnPtr(columns[2].release()), sink)) {
        return false;
      }
    }
    if (closing < batch_rows) {
      auto const slice = [&](ColumnPtr const& column) {
        return std::make_shared<::cudf::column>(
            ::cudf::slice(column->view(), {closing, batch_rows}).front(), env.stream, env.mr);
      };
      Pairs const rest{slice(batch->queries), slice(batch->targets), slice(batch->distances)};
      keep_open();
      return emit_paged(env, left, right, rest, page, sink, emitted);
    }
    keep_open();
    return true;
  }

  static std::uint64_t per_pair(Frame const& left, Frame const& right) noexcept {
    // The SDK's two UINT64 ids and distance, the two INT32 frame maps, the
    // page's UINT64 row id and lineage columns and its distance, and an
    // allowance for what a consumer gathers per pair.
    auto const ids = 2 + left.lineage.size() + right.lineage.size();
    return std::uint64_t{24} + 8 + 8 * ids + 8 + 64;
  }

  static std::uint64_t page_capacity(Env& env, Frame const& left, Frame const& right) {
    std::uint64_t page = env.knn_join_page_capacity;
    if (page == 0) page = env.page_bytes() / per_pair(left, right);
    return std::clamp<std::uint64_t>(page, 1, kMaximum);
  }

  bool emit(Env& env, Frame const& left, Frame const& right, ColumnPtr queries, ColumnPtr target_positions,
            ColumnPtr distances, PageSink const& sink) const {
    if (errored != nullptr) {
      auto const raised = gather_one(env, errored->view(), queries->view());
      auto const kept = ::cudf::unary_operation(raised->view(), ::cudf::unary_operator::NOT,
                                              env.stream, env.mr);
      auto columns = cudf_compat::apply_retention_mask(
                         ::cudf::table_view{{queries->view(), target_positions->view(),
                                           distances->view()}},
                         kept->view(), env.stream, env.mr)
                         ->release();
      queries = ColumnPtr(columns[0].release());
      target_positions = ColumnPtr(columns[1].release());
      distances = ColumnPtr(columns[2].release());
    }
    if (positions != nullptr) return (*positions)(queries->view(), target_positions->view(), distances->view());
    return KnnJoinState::emit_page(env, region.join, left, right, std::move(queries),
                                   std::move(target_positions), std::move(distances), sink);
  }

  bool empty_page(Env& env, Frame const& left, Frame const& right, PageSink const& sink) const {
    auto const empty = [](::cudf::type_id type) {
      return ColumnPtr(::cudf::make_empty_column(::cudf::data_type{type}).release());
    };
    return emit(env, left, right, empty(::cudf::type_id::INT32), empty(::cudf::type_id::INT32),
                empty(::cudf::type_id::FLOAT64), sink);
  }

  // Expand each target geometry row to every original frame occurrence.
  // Fixed-k keeps its first k per query across batches; all-minimum keeps all.
  // The k nearest distinct targets hold at least k frame rows, none farther
  // than any frame row outside them.
  Pairs keep_nearest(Env& env, Batch const& batch) {
    auto [pair_at, frame_at] = cudf_compat::inner_join(
        ::cudf::table_view{{batch.targets->view()}},
        ::cudf::table_view{{prepared->targets.repeated_rows()->view()}}, ::cudf::null_equality::EQUAL,
        env.stream, env.mr);
    auto const count = static_cast<::cudf::size_type>(pair_at->size());
    ::cudf::column_view const pairs{::cudf::data_type{::cudf::type_id::INT32}, count, pair_at->data(),
                                  nullptr, 0};
    ::cudf::column_view const frames{::cudf::data_type{::cudf::type_id::INT32}, count,
                                   frame_at->data(), nullptr, 0};
    auto const order = cudf_compat::sorted_order(::cudf::table_view{{pairs, frames}}, {}, {},
                                                 env.stream, env.mr, env.mr);
    auto const pair_order = gather_one(env, pairs, order->view());
    auto queries = gather_one(env, batch.queries->view(), pair_order->view());
    auto distances = gather_one(env, batch.distances->view(), pair_order->view());
    auto frame_targets = gather_one(env, frames, order->view());
    if (region.all_minimum) {
      return Pairs{ColumnPtr(queries.release()), ColumnPtr(frame_targets.release()),
                   ColumnPtr(distances.release())};
    }
    // Rank of each pair inside its query's run of equal queries (batch
    // queries ascend), plus what the previous batch kept for that query.
    auto const starts = cudf_compat::ascending_lower_bound(
        ::cudf::table_view{{queries->view()}}, ::cudf::table_view{{queries->view()}},
        ::cudf::null_order::AFTER, env.stream, env.mr);
    ::cudf::numeric_scalar<std::int32_t> zero{0, true, env.stream, env.mr};
    auto const sequence = ::cudf::sequence(count, zero, env.stream, env.mr);
    auto rank = ::cudf::binary_operation(sequence->view(), starts->view(),
                                       ::cudf::binary_operator::SUB,
                                       ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
    if (carry_query.has_value()) {
      ::cudf::numeric_scalar<std::int32_t> last{*carry_query, true, env.stream, env.mr};
      auto const continued =
          ::cudf::binary_operation(queries->view(), last, ::cudf::binary_operator::EQUAL,
                                 ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
      ::cudf::numeric_scalar<std::int64_t> carried{carry_count, true, env.stream, env.mr};
      ::cudf::numeric_scalar<std::int64_t> none{0, true, env.stream, env.mr};
      auto const extra = ::cudf::copy_if_else(carried, none, continued->view(), env.stream, env.mr);
      rank = ::cudf::binary_operation(rank->view(), extra->view(), ::cudf::binary_operator::ADD,
                                    ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
    }
    ::cudf::numeric_scalar<std::int64_t> k{static_cast<std::int64_t>(region.k), true, env.stream,
                                         env.mr};
    auto const keep = ::cudf::binary_operation(rank->view(), k, ::cudf::binary_operator::LESS,
                                             ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                             env.mr);
    auto kept = cudf_compat::apply_retention_mask(
        ::cudf::table_view{{queries->view(), frame_targets->view(), distances->view()}},
        keep->view(), env.stream, env.mr);
    auto columns = kept->release();
    Pairs result{ColumnPtr(columns[0].release()), ColumnPtr(columns[1].release()),
                 ColumnPtr(columns[2].release())};
    auto const size = result.queries->size();
    if (size != 0) {
      auto const tail = ::cudf::get_element(result.queries->view(), size - 1, env.stream, env.mr);
      auto const query =
          static_cast<::cudf::numeric_scalar<std::int32_t> const&>(*tail).value(env.stream);
      auto const first = cudf_compat::ascending_lower_bound(
          ::cudf::table_view{{result.queries->view()}},
          ::cudf::table_view{{::cudf::slice(result.queries->view(), {size - 1, size}).front()}},
          ::cudf::null_order::AFTER, env.stream, env.mr);
      auto const at = ::cudf::get_element(first->view(), 0, env.stream, env.mr);
      auto const begin = static_cast<::cudf::numeric_scalar<::cudf::size_type> const&>(*at).value(
          env.stream);
      carry_count = (carry_query == query ? carry_count : 0) + (size - begin);
      carry_query = query;
    }
    return result;
  }

  void run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
           PageSink const& sink) {
    if (streamed == Streamed::kRight) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN join target side is not resident");
    }
    if (positions == nullptr) ++env.knn_join.runs;
    errored.reset();
    if (left.rows == 0 || right.rows == 0) {
      (void)empty_page(env, left, right, sink);
      return;
    }
    auto const stop_rows = env.join_stop_rows;
    auto const query = query_operand(env, left, right);
    if (!region.rank_absent_last && (query.null_constant || query.family_mask == 0)) {
      (void)empty_page(env, left, right, sink);
      return;
    }
    (void)keep_winners(env, right, false);
    auto const& target = target_operand(env, right);
    // A side whose geometry evaluates as a NULL constant (a zero-row
    // relation such as LIMIT 0 or an empty chunk, or a query page of only
    // NULL-extended rows) has no present operand: no cursor pair, though
    // under RANKS_NULL_EMPTY_LAST every query row still takes its NULL
    // distances.
    if (query.null_constant || target.null_constant) {
      bool emitted = false;
      if (region.rank_absent_last) {
        prepare_fill(env, right, target);
        if (!emit_ranked(env, left, right, nullptr, page_capacity(env, left, right), sink,
                         emitted)) {
          return;
        }
      }
      if (!emitted) (void)empty_page(env, left, right, sink);
      return;
    }
    // Planning admits only per-row operands (a LIMIT 1 side included).
    if (query.constant || target.constant) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN join constant operand");
    }
    if (!prepared->decided) {
      prepared->decided = true;
      if (target.family_mask == 0) {
        prepared->no_pairs = true;
      } else if (!indexable_geometry(target)) {
        not_executable(stage,
                       "a target index holds Point, LineString, Polygon or MultiPolygon rows; "
                       "observed families " +
                           family_names(target.family_mask));
      }
    }
    if (!prepared->no_pairs && !prepared->targets.prepared()) {
      prepared->targets.prepare(env, right, target, "KNN join");
      if (prepared->targets.empty()) {
        prepared->no_pairs = true;
      } else if (!prepared->targets.reused()) {
        ++env.knn_join.index_preparations;
      }
    }
    if (prepared->targets.prepared() && &right != prepared->targets.frame()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN join target frame changed");
    }
    // Pages: the budget bounds every emitted page; a cursor pair expands to
    // up to (target repetition) page rows, so the cursor asks for page / that
    // pairs, and a larger expansion is split below.
    auto const page = page_capacity(env, left, right);
    if (region.rank_absent_last) prepare_fill(env, right, target);
    if (prepared->no_pairs || query.family_mask == 0 || left.rows == 0) {
      bool emitted = false;
      if (region.rank_absent_last &&
          !emit_ranked(env, left, right, nullptr, page, sink, emitted)) {
        return;
      }
      if (!emitted) (void)empty_page(env, left, right, sink);
      return;
    }
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect KNN join queries");
    auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, query.handle, &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect KNN join queries");
    }
    // Domain position = query frame row, so the cursor's order (query,
    // distance, target) is the frame's; a repeated query geometry is
    // searched once per frame row reading it.
    auto const domain = point_domain(env, left, query, info.identity, DomainShape::kFrameOrder);
    if (domain.compacted != nullptr) ++env.knn_join.compacted_query_runs;
    // Fixed-k workspace scales with distinct targets; frame repetitions are
    // trimmed after expansion. All-minimum retains query-local search state.
    auto const nearest = region.all_minimum
                             ? 0
                             : std::min<std::uint64_t>(region.k, prepared->targets.info().rows);
    auto const bound = saturating_product(
        domain.rows, region.all_minimum ? prepared->targets.info().rows : nearest);
    auto ceiling = std::clamp<std::uint64_t>(
        std::min(page / prepared->targets.multiplicity(), bound), 1, kMaximum);
    // The cursor fills each page across query tiles, so a budget-sized first
    // page would run the whole domain before a consumer that stops early (a
    // LIMIT) sees a row. For such a consumer pages start at one query tile's
    // pairs, or the rows it still needs if more, and double up to the budget
    // page: it stops after about one tile's work, while a large domain still
    // drains in O(log) pages. A consumer that reads every page takes the
    // budget page at once. A capacity halving lowers the ceiling for the
    // rest of the run.
    auto const tile = saturating_product(CUGEO_GEOMETRY_CUDF_NATIVE_POINT_TILE_LIMIT, nearest);
    auto capacity =
        stop_rows == 0 ? ceiling : std::min(ceiling, std::max({tile, stop_rows, grown}));
    if (env.knn_join.first_page_capacity == 0) env.knn_join.first_page_capacity = capacity;
    carry_query.reset();
    carry_count = 0;
    std::optional<NearestCursor> cursor;
    std::optional<StatusError> refused;
    try {
      cursor.emplace(env, domain, prepared->targets, nearest, region);
    } catch (StatusError const& raised) {
      if (raised.status() != CUGEO_GEOMETRY_CUDF_MIXED_SRID) throw;
      refused = mixed_srids(env, left, right, query, target);
      if (!refused.has_value()) throw;
    }
    if (cursor.has_value()) cursor->count_strategy(env);
    bool emitted = false;
    // Under a LIMIT (scope) the SRID error is recorded there, and the run
    // emits the pairs of the query rows that raise nothing: a NULL query
    // row's NULL-distance pairs under rank_absent_last, otherwise none.
    if (refused.has_value()) {
      if (scope == nullptr) throw *refused;
      scope->record(*refused);
      if (region.rank_absent_last &&
          !emit_ranked(env, left, right, nullptr, page, sink, emitted)) {
        return;
      }
      if (!emitted) (void)empty_page(env, left, right, sink);
      return;
    }
    for (;;) {
      auto const requested = capacity;
      auto batch = cursor->next(env, capacity);
      if (capacity < requested) ceiling = capacity;
      capacity = grown = capacity > ceiling / 2 ? ceiling : capacity * 2;
      if (!batch.has_value()) break;
      if (batch->queries->size() == 0) continue;
      env.knn_join.cursor_pairs += static_cast<std::uint64_t>(batch->queries->size());
      // Target geometry rows -> target frame positions.
      Pairs pairs;
      if (prepared->targets.repeated_rows() != nullptr) {
        pairs = keep_nearest(env, *batch);
      } else {
        pairs.queries = std::move(batch->queries);
        pairs.distances = std::move(batch->distances);
        pairs.targets = prepared->targets.dense() ? ColumnPtr(std::move(batch->targets))
                                        : ColumnPtr(gather_one(env, prepared->targets.inverse()->view(),
                                                               batch->targets->view()));
      }
      if (pairs.queries->size() == 0) continue;
      if (!emit_ranked(env, left, right, &pairs, page, sink, emitted)) {
        return;  // the cursor's owner cancels it
      }
    }
    if (region.rank_absent_last &&
        !emit_ranked(env, left, right, nullptr, page, sink, emitted)) {
      return;
    }
    if (!emitted) (void)empty_page(env, left, right, sink);
  }
};

KnnJoinState::KnnJoinState(StagePlan const& plan, std::size_t stage, RowErrorScope* scope)
    : impl_(std::make_unique<Impl>(plan, stage, plan.knn_join(stage), scope)) {}

KnnJoinState::~KnnJoinState() = default;

std::unique_ptr<PairJoinState> KnnJoinState::new_pass() const {
  auto pass = std::make_unique<KnnJoinState>(impl_->plan, impl_->stage, impl_->scope);
  pass->impl_->prepared = impl_->prepared;
  return pass;
}

void KnnJoinState::run(Env& env, Frame const& left, Frame const& right, Streamed streamed,
                       PageSink const& sink) {
  impl_->run(env, left, right, streamed, sink);
}

void KnnJoinState::run_positions(Env& env, Frame const& left, Frame const& right,
                                 PositionSink const& sink) {
  struct Reset final {
    PositionSink const*& positions;
    ~Reset() { positions = nullptr; }
  } reset{impl_->positions};
  impl_->positions = &sink;
  impl_->run(env, left, right, Streamed::kNone, [](Frame const&) { return true; });
}

std::shared_ptr<::cudf::column> KnnJoinState::errored_queries() const { return impl_->errored; }

std::unique_ptr<::cudf::column> KnnJoinState::absent_targets(Env& env, Frame const& right) {
  auto const& target = impl_->target_operand(env, right);
  if (target.null_constant) {
    auto const all = ::cudf::numeric_scalar<bool>{true, true, env.stream, env.mr};
    return ::cudf::make_column_from_scalar(all, right.rows, env.stream, env.mr);
  }
  return impl_->absent(env, target, right, false);
}

std::uint64_t KnnJoinState::page_capacity(Env& env, Frame const& left, Frame const& right) {
  return Impl::page_capacity(env, left, right);
}

bool KnnJoinState::emit_page(Env& env, std::size_t join, Frame const& left, Frame const& right,
                             ColumnPtr queries, ColumnPtr targets, ColumnPtr distances,
                             PageSink const& sink) {
  auto const pairs = static_cast<std::uint64_t>(queries->size());
  ++env.knn_join.pages;
  env.knn_join.pairs += pairs;
  env.knn_join.max_page_pairs = std::max(env.knn_join.max_page_pairs, pairs);
  if (auto const* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->knn_join_count_page_nulls) {
    auto const view = distances->view();
    auto const counted =
        view.nullable() ? ::cudf::null_count(view.null_mask(), view.offset(),
                                           view.offset() + view.size(), env.stream)
                        : 0;
    ++env.knn_join.null_counted_pages;
    if (counted != view.null_count()) ++env.knn_join.null_count_mismatches;
  }
  auto page = pair_frame(env, left, right, std::move(queries), std::move(targets));
  page.distance = std::move(distances);
  page.distance_source = join;
  return sink(page);
}

}
