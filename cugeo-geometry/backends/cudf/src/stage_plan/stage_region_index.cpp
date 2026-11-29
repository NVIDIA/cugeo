// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_region_index.hpp"

#include "api_boundary.hpp"
#include "host_group_keys.hpp"
#include "spatial_status.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_device_columns.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// Relation row i is geometry row i.
bool dense_over(Frame const& relation, GeometryColumn const& geometry) noexcept {
  return geometry.lineage == 0 && geometry.carried == nullptr && relation.dense_first.has_value() &&
         *relation.dense_first == geometry.base_first_row &&
         static_cast<std::uint64_t>(relation.rows) == geometry.rows;
}

cugeo_geometry_cuda_cuda_row_selection_desc row_selection(Env& env, ::cudf::column_view rows) {
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
  request.count = static_cast<std::uint64_t>(rows.size());
  request.rows = rows.size() == 0 ? nullptr : rows.data<std::uint64_t>();
  request.rows_bytes = static_cast<std::uint64_t>(rows.size()) * sizeof(std::uint64_t);
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  return request;
}

}

RegionIndex::~RegionIndex() { release_index(); }

void RegionIndex::release_index() noexcept {
  if (registry_ != nullptr && index_.use_count() == 1) registry_->erase(registered_);
  registry_ = nullptr;
  index_.reset();
}

void RegionIndex::reset() noexcept {
  prepared_ = false;
  reused_ = false;
  lease_.reset();
  frame_ = nullptr;
  dense_ = false;
  keys_.clear();
  key_validity_.clear();
  selection_.reset();
  release_index();
  info_ = {};
  inverse_.reset();
  repeated_rows_.reset();
  multiplicity_ = 1;
  failure_ = {};
}

void RegionIndex::prepare(Env& env, Frame const& frame, GeometryColumn const& geometry,
                          std::string const& what, std::optional<::cudf::column_view> keys,
                          IndexSharing sharing) {
  prepared_ = true;
  frame_ = &frame;
  failure_ = {};
  auto const fail = [&](cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic,
                        std::string const& subject, bool published) {
    failure_ = {status, published};
    throw_spatial_failure(status, diagnostic, subject.c_str());
  };
  if (frame.rows == 0 || geometry.rows == 0) return;
  dense_ = dense_over(frame, geometry);
  auto const call = [&](char const* verb, char const* noun) {
    auto subject = std::string{verb} + " " + what + " " + noun;
    env.spatial_call(subject.c_str());
    return subject;
  };
  auto const retained = dense_ && !keys.has_value() && sharing == IndexSharing::kShare &&
                        geometry.prepared != nullptr &&
                        geometry.prepared->geometry() == geometry.handle;
  if (retained) {
    auto hit = geometry.prepared->lease_index();
    if (hit.index != nullptr) {
      index_.reset(hit.index, IndexRelease{});
      lease_ = std::move(hit.lease);
      reused_ = true;
      ++env.prepared_index_hits;
      info_ = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      auto const subject = call("inspect", "index");
      auto const status = cugeo_geometry_cuda_index_get_info(index_.get(), &info_, &diagnostic);
      if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(status, diagnostic, subject, false);
      return;
    }
  }
  // Every row of the geometry, without group keys: an index another holder
  // prepared for the same geometry version in this execution is this one.
  std::optional<RegionIndexKey> key;
  if (dense_ && !keys.has_value() && sharing == IndexSharing::kShare && !retained &&
      env.region_index_sharing) {
    auto geometry_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const subject = call("inspect", "regions");
    auto const status =
        cugeo_geometry_cuda_geometry_get_info(env.spatial, geometry.handle, &geometry_info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(status, diagnostic, subject, false);
    auto const& identity = geometry_info.identity;
    key = RegionIndexKey{geometry.handle, identity.hi, identity.lo, identity.srid,
                         identity.assurance};
    if (auto const found = env.region_indexes.find(*key); found != env.region_indexes.end()) {
      if (auto held = found->second.lock()) {
        index_ = std::move(held);
        registry_ = &env.region_indexes;
        registered_ = *key;
        reused_ = true;
        info_ = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
        diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const inspected = call("inspect", "index");
        auto const got = cugeo_geometry_cuda_index_get_info(index_.get(), &info_, &diagnostic);
        if (got != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(got, diagnostic, inspected, false);
        return;
      }
    }
  }
  // The frame's geometry row per position (a sparse frame only).
  std::unique_ptr<::cudf::column> positions;
  if (!dense_) positions = geometry_rows(env, frame, geometry);
  auto group_keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
  group_keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
  group_keys.rows = geometry.rows;
  if (keys.has_value()) {
    if (keys->size() != frame.rows || keys->type().id() != ::cudf::type_id::INT64) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "region index group keys");
    }
    // Geometry-aligned keys: a row the frame does not select is NULL.
    auto host = [&]() {
      if (dense_) return host_group_keys(*keys, env.stream, env.mr);
      auto const rows = static_cast<::cudf::size_type>(geometry.rows);
      auto target = constant_column(::cudf::data_type{::cudf::type_id::INT64}, 0, rows, env.stream,
                                    env.mr);
      target->set_null_mask(
          ::cudf::create_null_mask(rows, ::cudf::mask_state::ALL_NULL, env.stream, env.mr), rows);
      auto const aligned = ::cudf::scatter(::cudf::table_view{{*keys}}, positions->view(),
                                         ::cudf::table_view{{target->view()}}, env.stream, env.mr);
      return host_group_keys(aligned->get_column(0).view(), env.stream, env.mr);
    }();
    keys_ = std::move(host.values);
    key_validity_ = std::move(host.validity);
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const subject = call("inspect", "regions");
    auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, geometry.handle, &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(status, diagnostic, subject, false);
    group_keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_VALUES;
    group_keys.values = keys_.data();
    group_keys.validity = key_validity_.data();
    group_keys.version_hi = info.identity.hi;
    group_keys.version_lo = info.identity.lo;
  }
  cugeo_geometry_cuda_index* raw{};
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  std::string subject;
  cugeo_geometry_cuda_status status{};
  if (dense_) {
    subject = call("prepare", "index");
    status =
        cugeo_geometry_cuda_index_prepare(env.spatial, geometry.handle, &group_keys, &raw, &stats, &diagnostic);
  } else {
    // The frame selects a subset (or reorders) the region geometry: index
    // only the selected rows, and map region rows back to frame positions.
    auto const rows = ::cudf::cast(positions->view(), ::cudf::data_type{::cudf::type_id::UINT64},
                                 env.stream, env.mr);
    auto const request = row_selection(env, rows->view());
    cugeo_geometry_cuda_result* mask{};
    subject = call("select", "regions");
    status = cugeo_geometry_cuda_region_selection_create_device(env.spatial, geometry.handle, &request, &mask,
                                                  nullptr, &diagnostic);
    selection_.reset(mask);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(status, diagnostic, subject, mask != nullptr);
    auto telemetry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    subject = call("prepare selected", "index");
    status = cugeo_geometry_cuda_index_prepare_selected(env.spatial, geometry.handle, selection_.get(), &group_keys,
                                          &raw, &telemetry, &stats, &diagnostic);
    auto const distinct =
        ::cudf::distinct(::cudf::table_view{{positions->view()}}, {0},
                       ::cudf::duplicate_keep_option::KEEP_ANY, ::cudf::null_equality::EQUAL,
                       ::cudf::nan_equality::ALL_EQUAL, env.stream, env.mr)
            ->num_rows();
    if (distinct == frame.rows) {
      auto target = constant_column(::cudf::data_type{::cudf::type_id::INT32},
                                    static_cast<std::uint32_t>(-1),
                                    static_cast<::cudf::size_type>(geometry.rows), env.stream,
                                    env.mr);
      auto const sequence = row_positions(env, frame.rows);
      auto scattered = ::cudf::scatter(::cudf::table_view{{sequence->view()}}, positions->view(),
                                     ::cudf::table_view{{target->view()}}, env.stream, env.mr);
      inverse_ = std::shared_ptr<::cudf::column>(std::move(scattered->release().front()).release());
    } else {
      // Region rows repeat (a breaker over PAIRS): the index holds each
      // selected geometry row once (the mask ignores duplicates); every
      // emitted pair expands to all frame rows of its region.
      ::cudf::groupby::groupby grouping{::cudf::table_view{{positions->view()}}};
      std::vector<::cudf::groupby::aggregation_request> requests(1);
      requests[0].values = positions->view();
      requests[0].aggregations.push_back(
          ::cudf::make_count_aggregation<::cudf::groupby_aggregation>());
      auto grouped = grouping.aggregate(requests, env.stream, env.mr);
      auto const counts = ::cudf::cast(grouped.second.front().results.front()->view(),
                                     ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
      auto const most = ::cudf::reduce(counts->view(),
                                     *::cudf::make_max_aggregation<::cudf::reduce_aggregation>(),
                                     ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
      multiplicity_ = static_cast<std::uint64_t>(std::max<std::int64_t>(
          1, static_cast<::cudf::numeric_scalar<std::int64_t> const&>(*most).value(env.stream)));
      repeated_rows_ = std::shared_ptr<::cudf::column>(positions.release());
    }
  }
  if (raw != nullptr) index_.reset(raw, IndexRelease{});
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(status, diagnostic, subject, raw != nullptr);
  info_ = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  subject = call("inspect", "index");
  status = cugeo_geometry_cuda_index_get_info(index_.get(), &info_, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(status, diagnostic, subject, false);
  if (retained) lease_ = geometry.prepared->retain_index(index_.get());
  if (key.has_value()) {
    env.region_indexes[*key] = index_;
    registry_ = &env.region_indexes;
    registered_ = *key;
    env.region_index_peak = std::max(env.region_index_peak, env.region_indexes.size());
  }
}

void RegionIndex::share(Env& env, GeometryColumn const& geometry) {
  if (!prepared_ || index_ == nullptr || registry_ != nullptr || !dense_ || !keys_.empty() ||
      !env.region_index_sharing) {
    return;
  }
  auto geometry_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  static constexpr char kSubject[] = "inspect shared index regions";
  env.spatial_call(kSubject);
  auto const status =
      cugeo_geometry_cuda_geometry_get_info(env.spatial, geometry.handle, &geometry_info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, kSubject);
  auto const& identity = geometry_info.identity;
  if (identity.hi != info_.key_version_hi || identity.lo != info_.key_version_lo) return;
  RegionIndexKey const key{geometry.handle, identity.hi, identity.lo, identity.srid,
                           identity.assurance};
  auto& entry = env.region_indexes[key];
  if (!entry.expired()) return;
  entry = index_;
  registry_ = &env.region_indexes;
  registered_ = key;
  env.region_index_peak = std::max(env.region_index_peak, env.region_indexes.size());
}

void RegionIndex::to_frame(Env& env, std::unique_ptr<::cudf::column>& rows,
                           std::unique_ptr<::cudf::column>& other) const {
  if (repeated_rows_ != nullptr) {
    // Each pair once per frame row of its geometry row (inner join of the
    // pair's geometry row against the frame's geometry rows).
    auto [pair_at, frame_at] =
        cudf_compat::inner_join(::cudf::table_view{{rows->view()}},
                                ::cudf::table_view{{repeated_rows_->view()}},
                                ::cudf::null_equality::EQUAL, env.stream, env.mr);
    auto const expanded = static_cast<::cudf::size_type>(pair_at->size());
    ::cudf::column_view const pairs_view{::cudf::data_type{::cudf::type_id::INT32}, expanded,
                                       pair_at->data(), nullptr, 0};
    auto gathered = cudf_compat::gather(::cudf::table_view{{other->view()}}, pairs_view,
                                        ::cudf::out_of_bounds_policy::DONT_CHECK,
                                        ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                        env.mr, env.mr);
    other = std::move(gathered->release().front());
    rows = std::make_unique<::cudf::column>(std::move(*frame_at), rmm::device_buffer{}, 0);
  } else if (!dense_) {
    auto gathered = cudf_compat::gather(::cudf::table_view{{inverse_->view()}}, rows->view(),
                                        ::cudf::out_of_bounds_policy::DONT_CHECK,
                                        ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                        env.mr, env.mr);
    rows = std::move(gathered->release().front());
  }
}

}
