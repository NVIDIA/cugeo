// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_join_source.hpp"

#include "api_boundary.hpp"
#include "pair_lease.hpp"
#include "prepared_point_region_count_consumer.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <limits>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ResultOwner = cugeo::geometry::cuda::result;

std::unique_ptr<::cudf::column> empty_int32() {
  return ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32});
}

// SDK row ids (UINT64) minus `offset`, as INT32 positions.
std::unique_ptr<::cudf::column> positions(Env& env, ::cudf::column_view ids, std::uint64_t offset) {
  if (offset == 0) {
    return ::cudf::cast(ids, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
  }
  return offset_ids(ids, offset, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
}

// A pair cursor: cancelled unless it reported DONE, then released.
class CursorSource final : public PairSource {
 public:
  CursorSource(Env& env, PointDomain const& domain, cugeo_geometry_cuda_index* index,
               cugeo_geometry_cuda_index_info const& index_info, PairRequest const& pairs,
               std::uint64_t begin)
      : reusable_lease_(sdk_device_lease(env.retained_leases)), domain_(domain), point_region_(pairs.order == CUGEO_GEOMETRY_CUDA_POINT_REGION) {
    ++env.spatial_join.cursor_runs;
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = pairs.operation;
    request.operand_order = pairs.order;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    // The SQL-left domain: the Point range under POINT_REGION, the whole
    // prepared region index under REGION_POINT (the Point domain is then the
    // whole Point geometry).
    request.left_offset = point_region_ ? domain.offset + begin : 0;
    request.left_count = point_region_ ? domain.rows - begin : index_info.rows;
    request.expected_region_identity = index_info.region_identity;
    request.expected_key_version_hi = index_info.key_version_hi;
    request.expected_key_version_lo = index_info.key_version_lo;
    if (pairs.radius.has_value()) {
      request.radius = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
      request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
      request.radius.scalar_validity = 1;
      request.radius.scalar_value = *pairs.radius;
      request.radius.count = 1;
    }
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    stats_ = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    env.spatial_call("create spatial join cursor");
    auto const status = cugeo_geometry_cuda_pair_cursor_create(env.spatial, domain.geometry, index, &request,
                                                 &cursor_, &stats_, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || cursor_ == nullptr) {
      throw_spatial_failure(status, diagnostic, "create spatial join cursor");
    }
  }

  ~CursorSource() override {
    if (cursor_ == nullptr) return;
    if (!done_) {
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      (void)cugeo_geometry_cuda_pair_cursor_cancel(cursor_, &diagnostic);
    }
    cugeo_geometry_cuda_pair_cursor_release(cursor_);
  }

  std::optional<RowPairs> next(Env& env, std::uint64_t& capacity) override {
    if (done_) return std::nullopt;
    cugeo_geometry_cuda_result* raw{};
    auto const requested = capacity;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("advance spatial join cursor");
    auto status = next_pair_batch(cursor_, capacity, &raw, stats_, diagnostic, next_ms_,
                                  "spatial join pair cursor capacity",
                                  &Env::inject_pair_capacity, &env);
    ResultOwner batch{raw};
    // One retry per halving next_pair_batch made (deterministic).
    for (auto tried = requested; tried > capacity; tried = std::max<std::uint64_t>(1, tried / 2)) {
      ++env.spatial_join.capacity_retries;
    }
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "advance spatial join cursor");
    }
    if (!batch) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing spatial join pair batch");
    }
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    status = cugeo_geometry_cuda_result_get_info(batch.get(), &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || info.kind != CUGEO_GEOMETRY_CUDA_RESULT_PAIRS || info.length > capacity) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed spatial join pair batch");
    }
    RowPairs pairs{empty_int32(), empty_int32(), std::nullopt};
    if (info.length != 0) {
      auto lease = std::move(reusable_lease_);
      env.spatial_call("borrow spatial join pairs");
      auto const rows = borrow_pair_rows(
          lease, batch.get(), env.stream,
          {info.length, env.cuda_context, env.device_ordinal}, "borrow spatial join pairs",
          "malformed spatial join pair lease");
      auto const length = static_cast<::cudf::size_type>(rows.length);
      // Pair ids are original rows in the request's operand order.
      ::cudf::column_view const point_ids{::cudf::data_type{::cudf::type_id::UINT64}, length,
                                        point_region_ ? rows.left_rows : rows.right_rows,
                                        nullptr, 0};
      ::cudf::column_view const region_ids{::cudf::data_type{::cudf::type_id::UINT64}, length,
                                         point_region_ ? rows.right_rows : rows.left_rows,
                                         nullptr, 0};
      pairs.points = positions(env, point_ids, domain_.offset);
      pairs.regions = positions(env, region_ids, 0);
      // The positions are ordered on the stream; release blocks until it drains.
      lease.release("release spatial join pairs");
      reusable_lease_ = std::move(lease);
    }
    auto cursor_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pair_cursor_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("inspect spatial join cursor");
    status = cugeo_geometry_cuda_pair_cursor_get_info(cursor_, &cursor_info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect spatial join cursor");
    }
    if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
      auto completed = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pair_cursor_telemetry>();
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      env.spatial_call("inspect spatial join cursor telemetry");
      status = cugeo_geometry_cuda_pair_cursor_get_telemetry(cursor_, &completed, &diagnostic);
      if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
        throw_spatial_failure(status, diagnostic, "inspect spatial join cursor telemetry");
      }
      env.spatial_join.add_pairs(completed.candidate_pairs, completed.refinement_pairs,
                                 completed.exact_match_pairs);
      done_ = true;
    } else if (cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
      throw StatusError(map_spatial_status(cursor_info.terminal_status),
                        "terminal spatial join cursor state");
    }
    return pairs;
  }

 private:
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> reusable_lease_;
  PointDomain const& domain_;
  bool point_region_{};
  cugeo_geometry_cuda_pair_cursor* cursor_{};
  bool done_{};
  cugeo_geometry_cuda_stats stats_{};
  double next_ms_{};
};

// Classification slices of the domain, each Point once; the pairs of a slice
// are handed out in batches of at most the requested capacity.
class ClassifiedSource final : public PairSource {
 public:
  ClassifiedSource(RetainedLeases retained, PointDomain const& domain, cugeo_geometry_cuda_index* index,
                   cugeo_geometry_cuda_index_info const& index_info, std::uint32_t operation,
                   std::uint64_t pair_bound)
      : reusable_lease_(sdk_device_lease(retained)), domain_(domain),
        index_(index),
        index_info_(index_info),
        operation_(operation),
        pair_bound_(std::clamp<std::uint64_t>(
            pair_bound, 1,
            static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()))) {}

  // Fills the batch across slices (as the cursor fills its pages across
  // Points), so only the last batch of a run is short.
  std::optional<RowPairs> next(Env& env, std::uint64_t& capacity) override {
    if (fallback_ != nullptr) return fallback_->next(env, capacity);
    std::vector<RowPairs> pieces;
    std::uint64_t filled{};
    while (filled < capacity) {
      if (current_.points != nullptr && position_ < current_.points->size()) {
        pieces.push_back(take(env, capacity - filled));
        filled += static_cast<std::uint64_t>(pieces.back().points->size());
        continue;
      }
      if (next_point_ >= domain_.rows) break;
      if (slice_ == 0) slice_ = std::max<std::uint64_t>(1, capacity);
      if (!classify(env)) {
        // The rest of the domain runs through the pair cursor. The caller
        // only classifies when the Point and region CRS agree, so the Point-
        // first order raises nothing the SQL order would not.
        ++env.spatial_join.classify_declines;
        declined_ = true;
        fallback_ = cursor_source(env, domain_, index_, index_info_,
                                  PairRequest{operation_, CUGEO_GEOMETRY_CUDA_POINT_REGION, std::nullopt},
                                  next_point_);
        if (pieces.empty()) return fallback_->next(env, capacity);
        break;
      }
    }
    if (pieces.empty()) return std::nullopt;
    if (pieces.size() == 1) return std::move(pieces.front());
    std::vector<::cudf::column_view> points;
    std::vector<::cudf::column_view> regions;
    std::optional<std::uint64_t> expanded = std::uint64_t{0};
    for (auto const& piece : pieces) {
      points.push_back(piece.points->view());
      regions.push_back(piece.regions->view());
      if (!expanded.has_value() || !piece.expanded.has_value()) {
        expanded.reset();
      } else {
        *expanded = *piece.expanded > std::numeric_limits<std::uint64_t>::max() - *expanded
                        ? std::numeric_limits<std::uint64_t>::max()
                        : *expanded + *piece.expanded;
      }
    }
    return RowPairs{::cudf::concatenate(points, env.stream, env.mr),
                    ::cudf::concatenate(regions, env.stream, env.mr), expanded};
  }

  [[nodiscard]] bool declined() const noexcept override { return declined_; }

 private:
  RowPairs take(Env& env, std::uint64_t capacity) {
    auto const size = current_.points->size();
    auto const count = static_cast<::cudf::size_type>(
        std::min<std::uint64_t>(capacity, static_cast<std::uint64_t>(size - position_)));
    RowPairs batch;
    if (position_ == 0 && count == size) {
      batch = std::move(current_);
      current_ = RowPairs{};
    } else {
      auto slice = [&](std::unique_ptr<::cudf::column> const& column) {
        return std::make_unique<::cudf::column>(
            ::cudf::slice(column->view(), {position_, position_ + count}).front(), env.stream,
            env.mr);
      };
      batch = RowPairs{slice(current_.points), slice(current_.regions), std::nullopt};
    }
    position_ += count;
    return batch;
  }

  bool injected_decline(Env& env) const noexcept {
    auto* faults = env.faults;
    if (faults == nullptr) return false;
    auto const attempt = ++faults->classify_attempts;
    return faults->classify_decline_first != 0 && attempt >= faults->classify_decline_first &&
           attempt - faults->classify_decline_first < faults->classify_decline_count;
  }

  // Classifies the next slice into current_; false when cugeo-geometry-cuda
  // declines (the pair cursor takes over from next_point_).
  bool classify(Env& env) {
    env.spatial_call("classify spatial join Points");
    for (;;) {
      auto const count = std::min(slice_, domain_.rows - next_point_);
      auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_classification_desc>();
      request.spatial = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
      request.spatial.operation = operation_;
      request.spatial.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
      request.spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
      request.spatial.left_offset = domain_.offset + next_point_;
      request.spatial.left_count = count;
      request.spatial.expected_region_identity = index_info_.region_identity;
      request.spatial.expected_key_version_hi = index_info_.key_version_hi;
      request.spatial.expected_key_version_lo = index_info_.key_version_lo;
      request.expected_point_identity = domain_.identity;
      auto telemetry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
      auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      cugeo_geometry_cuda_result* raw{};
      auto const injected = Env::inject_pair_capacity(&env);
      auto const status =
          injected ? CUGEO_GEOMETRY_CUDA_CAPACITY
          : injected_decline(env)
              ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED
              : cugeo_geometry_cuda_classify_prepared_point_regions_device(env.spatial, domain_.geometry, index_,
                                                             &request, &raw, &telemetry, &stats,
                                                             &diagnostic);
      ResultOwner result{raw};
      if (status == CUGEO_GEOMETRY_CUDA_CAPACITY && !result) {
        if (slice_ > 1) {
          slice_ = std::max<std::uint64_t>(1, slice_ / 2);
          ++env.spatial_join.capacity_retries;
          continue;
        }
        // One Point that does not fit: exhausted (an injected failure, as
        // the cursor reports at one pair), else the cursor tries it.
        if (injected) throw_spatial_failure(status, diagnostic, "classify spatial join Points");
        return false;
      }
      if (fast_path_may_decline(status) && !result) {
        return false;
      }
      if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || !result) {
        throw_spatial_failure(status == CUGEO_GEOMETRY_CUDA_SUCCESS ? CUGEO_GEOMETRY_CUDA_DEVICE_ERROR : status, diagnostic,
                              "classify spatial join Points");
      }
      env.spatial_join.add_pairs(telemetry.candidate_pairs, telemetry.refinement_pairs,
                                 telemetry.exact_match_pairs);
      auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_classification_result_view>();
      auto lease = std::move(reusable_lease_);
      env.spatial_call("borrow spatial join classification");
      lease.acquire(
          [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* lease_diagnostic) noexcept {
            return cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
                result.get(), reinterpret_cast<CUstream>(env.stream.get()), &view, output,
                lease_diagnostic);
          },
          "borrow spatial join classification");
      if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS ||
          view.first_point != domain_.offset + next_point_ || view.point_count != count ||
          view.cuda_context != env.cuda_context || view.device_ordinal != env.device_ordinal ||
          (count != 0 && (view.match_counts == nullptr || view.first_regions == nullptr)) ||
          (view.multi_point_count != 0 &&
           (view.multi_points == nullptr || view.multi_offsets == nullptr ||
            view.multi_regions == nullptr))) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed spatial join classification");
      }
      env.spatial_join.point_order_pages += telemetry.point_order_pages;
      env.spatial_join.point_order_declines += telemetry.point_order_declines;
      // Counted before they are allocated: a slice with more pairs than a
      // page budget holds is classified in halves instead.
      auto const offsets =
          classification_offsets(view, domain_.groups.has_value() ? &*domain_.groups : nullptr,
                                 next_point_, env.stream, env.mr);
      if (static_cast<std::uint64_t>(offsets.total) > pair_bound_ && count > 1) {
        lease.release("release spatial join classification");
        reusable_lease_ = std::move(lease);
        slice_ = std::max<std::uint64_t>(1, count / 2);
        ++env.spatial_join.classify_splits;
        continue;
      }
      auto pairs = classification_pairs(view, offsets, static_cast<std::int32_t>(next_point_),
                                        env.stream, env.mr);
      // The pairs are ordered on the stream; release blocks until it drains.
      lease.release("release spatial join classification");
      reusable_lease_ = std::move(lease);
      result.reset();
      next_point_ += count;
      env.spatial_join.classified_points += count;
      current_ = std::move(pairs);
      position_ = 0;
      return true;
    }
  }

  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> reusable_lease_;
  PointDomain const& domain_;
  cugeo_geometry_cuda_index* index_;
  cugeo_geometry_cuda_index_info const& index_info_;
  std::uint32_t operation_;
  std::uint64_t pair_bound_;
  std::uint64_t slice_{};
  std::uint64_t next_point_{};
  RowPairs current_;
  ::cudf::size_type position_{};
  bool declined_{};
  std::unique_ptr<PairSource> fallback_;
};

// Points `rows` (UINT64 geometry rows) of `points` gathered into a fresh
// geometry that becomes `domain` (domain position k = rows[k]). The gather
// copies each row exactly (state, dimensions and coordinates).
void compact(Env& env, PointDomain& domain, GeometryColumn const& points,
             cugeo_geometry_cuda_geometry_identity const& identity, ::cudf::column_view rows) {
  auto derived = derived_point_identity(identity.hi, identity.lo, ++env.derived_geometries);
  derived.srid = identity.srid;
  domain.compacted = gather_geometry_rows(env, points.handle, rows, derived);
  domain.geometry = domain.compacted.get();
  domain.identity = derived;
  domain.offset = 0;
  domain.rows = static_cast<std::uint64_t>(rows.size());
}

}

std::uint32_t point_first_operation(std::uint32_t operation) noexcept {
  switch (operation) {
    case CUGEO_GEOMETRY_CUDA_CONTAINS: return CUGEO_GEOMETRY_CUDA_WITHIN;
    case CUGEO_GEOMETRY_CUDA_WITHIN: return CUGEO_GEOMETRY_CUDA_CONTAINS;
    case CUGEO_GEOMETRY_CUDA_COVERS: return CUGEO_GEOMETRY_CUDA_COVERED_BY;
    case CUGEO_GEOMETRY_CUDA_COVERED_BY: return CUGEO_GEOMETRY_CUDA_COVERS;
    default: return operation;
  }
}

PointDomain point_domain(Env& env, Frame const& frame, GeometryColumn const& points,
                         cugeo_geometry_cuda_geometry_identity const& identity, DomainShape shape) {
  PointDomain domain;
  domain.geometry = points.handle;
  domain.identity = identity;
  if (points.lineage == 0 && points.carried == nullptr && frame.dense_first.has_value() &&
      *frame.dense_first >= points.base_first_row) {
    auto const offset = *frame.dense_first - points.base_first_row;
    auto const count = static_cast<std::uint64_t>(frame.rows);
    if (offset <= points.rows && count <= points.rows - offset &&
        (shape != DomainShape::kWhole || (offset == 0 && count == points.rows))) {
      domain.offset = offset;
      domain.rows = count;
      return domain;
    }
  }
  // Sparse, reordered or repeated Points, compacted into a fresh geometry:
  // the frame's rows in frame order, or its distinct geometry rows.
  auto const rows = geometry_rows(env, frame, points);
  std::unique_ptr<::cudf::column> frame_order;
  if (shape == DomainShape::kFrameOrder) {
    frame_order = ::cudf::cast(rows->view(), ::cudf::data_type{::cudf::type_id::UINT64}, env.stream,
                             env.mr);
  } else {
    domain.groups = group_point_rows(rows->view(), env.stream, env.mr);
    ++env.spatial_join.compacted_point_runs;
  }
  auto const& gathered = frame_order != nullptr ? *frame_order : *domain.groups->distinct;
  compact(env, domain, points, identity, gathered.view());
  return domain;
}

PointDomain rows_domain(Env& env, GeometryColumn const& points,
                        cugeo_geometry_cuda_geometry_identity const& identity, ::cudf::column_view rows) {
  if (rows.type().id() != ::cudf::type_id::UINT64 || rows.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join Point domain rows");
  }
  PointDomain domain;
  compact(env, domain, points, identity, rows);
  return domain;
}

bool existence_rows(
    Env& env, PointDomain const& domain, cugeo_geometry_cuda_index* index,
    cugeo_geometry_cuda_index_info const& index_info, std::uint32_t operation, bool point_left,
    std::function<void(::cudf::column_view)> const& consume) {
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
  request.operation = operation;
  request.operand_order = point_left ? CUGEO_GEOMETRY_CUDA_POINT_REGION : CUGEO_GEOMETRY_CUDA_REGION_POINT;
  request.consumer = CUGEO_GEOMETRY_CUDA_EXISTS;
  request.left_offset = point_left ? domain.offset : 0;
  request.left_count = point_left ? domain.rows : index_info.rows;
  request.expected_region_identity = index_info.region_identity;
  request.expected_key_version_hi = index_info.key_version_hi;
  request.expected_key_version_lo = index_info.key_version_lo;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  cugeo_geometry_cuda_result* raw{};
  env.spatial_call("select spatial join existence");
  auto const status = cugeo_geometry_cuda_execute_prepared(env.spatial, domain.geometry, index, &request,
                                              &raw, &stats, &diagnostic);
  ResultOwner result{raw};
  if (status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED || status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION ||
      status == CUGEO_GEOMETRY_CUDA_CAPACITY) return false;
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "select spatial join existence");
  }
  if (!result) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing spatial join selection");
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("inspect spatial join selection");
  auto const inspected = cugeo_geometry_cuda_result_get_info(result.get(), &info, &diagnostic);
  if (inspected != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(inspected, diagnostic, "inspect spatial join selection");
  }
  if (info.kind != CUGEO_GEOMETRY_CUDA_RESULT_SELECTION || info.length > request.left_count ||
      info.length > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed spatial join selection");
  }
  ++env.spatial_join.existence_runs;
  env.spatial_join.existence_candidates += stats.candidate_pairs;
  env.spatial_join.existence_refinements += stats.refinement_pairs;
  env.spatial_join.existence_kernel_launches += stats.kernel_launches;
  env.spatial_join.existence_scalar_reads += stats.scalar_reads;
  env.spatial_join.existence_scratch_bytes =
      std::max(env.spatial_join.existence_scratch_bytes, stats.scratch_bytes);
  if (info.length == 0) return true;
  auto lease = sdk_device_lease(env.retained_leases);
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
  env.spatial_call("borrow spatial join selection");
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* error) noexcept {
        return cugeo_geometry_cuda_result_borrow_rows_device(result.get(),
                                               reinterpret_cast<CUstream>(env.stream.get()),
                                               &view, output, error);
      },
      "borrow spatial join selection");
  if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_SELECTION || view.length != info.length ||
      view.length > view.capacity || view.left_rows == nullptr || view.right_rows != nullptr ||
      view.cuda_context != env.cuda_context || view.device_ordinal != env.device_ordinal) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed spatial join selection lease");
  }
  ::cudf::column_view const ids{::cudf::data_type{::cudf::type_id::UINT64},
                               static_cast<::cudf::size_type>(view.length), view.left_rows,
                               nullptr, 0};
  consume(ids);
  lease.release("release spatial join selection");
  return true;
}

std::unique_ptr<PairSource> cursor_source(Env& env, PointDomain const& domain,
                                          cugeo_geometry_cuda_index* index, cugeo_geometry_cuda_index_info const& index_info,
                                          PairRequest const& request, std::uint64_t begin) {
  return std::make_unique<CursorSource>(env, domain, index, index_info, request, begin);
}

std::unique_ptr<PairSource> classified_source(RetainedLeases retained, PointDomain const& domain, cugeo_geometry_cuda_index* index,
                                              cugeo_geometry_cuda_index_info const& index_info,
                                              std::uint32_t operation,
                                              std::uint64_t pair_bound) {
  return std::make_unique<ClassifiedSource>(retained, domain, index, index_info, operation, pair_bound);
}

}
