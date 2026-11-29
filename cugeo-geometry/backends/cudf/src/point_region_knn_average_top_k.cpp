// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_knn_average_top_k.hpp"
#include "cuda_failure.hpp"
#include "point_region_knn_average_top_k_internal.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "cudf_compat.hpp"
#include "flat_key_groups.hpp"
#include "ordered_limit.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

static_assert(CUGEO_GEOMETRY_CUDA_KNN_PLANAR == 1 && CUGEO_GEOMETRY_CUDA_KNN_SPHEROID == 2,
              "cugeo-geometry-cuda fixed-k distance ABI changed");

constexpr auto kMaximumRows = static_cast<std::uint64_t>(
    std::numeric_limits<::cudf::size_type>::max());

}

namespace point_region_knn_average {

void require_spatial(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic,
                     char const* subject)
{
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, subject);
  }
}

void observe_stats(PointRegionKnnAverageTopKTelemetry& telemetry,
                   cugeo_geometry_cuda_stats const& stats)
{
  auto const logical = checked_add(
      stats.retained_bytes, stats.scratch_bytes,
      "point-region KNN logical spatial peak");
  if (stats.planned_peak < stats.runtime_baseline) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN physical spatial peak");
  }
  telemetry.spatial_logical_peak_bytes =
      std::max(telemetry.spatial_logical_peak_bytes, logical);
  telemetry.spatial_physical_peak_bytes = std::max(
      telemetry.spatial_physical_peak_bytes,
      stats.planned_peak - stats.runtime_baseline);
}

std::uint32_t read_device_u32(void const* device, ::cuda::stream_ref stream,
                              char const* subject)
{
  std::uint32_t value{};
  require_cuda(cudaMemcpyAsync(&value, device, sizeof(value), cudaMemcpyDeviceToHost,
                               stream.get()),
               subject);
  require_cuda(cudaStreamSynchronize(stream.get()), subject);
  return value;
}

std::uint64_t read_device_u64(void const* device, ::cuda::stream_ref stream,
                              char const* subject)
{
  std::uint64_t value{};
  require_cuda(cudaMemcpyAsync(&value, device, sizeof(value), cudaMemcpyDeviceToHost,
                               stream.get()),
               subject);
  require_cuda(cudaStreamSynchronize(stream.get()), subject);
  return value;
}

void reset_group_state(GroupState& state, ::cuda::stream_ref stream)
{
  if (state.exact.has_value()) state.exact->clear();
  constexpr char const* kReset = "reset point-region KNN AVG state";
  auto const clear = [&](rmm::device_buffer& buffer) {
    if (buffer.size() != 0) {
      require_cuda(cudaMemsetAsync(buffer.data(), 0, buffer.size(), stream.get()), kReset);
    }
  };
  require_cuda(cudaMemsetAsync(state.counts.data(), 0, state.counts.size(), stream.get()),
               kReset);
  clear(state.sums);
  clear(state.sum_squares);
  require_cuda(cudaMemsetAsync(state.status.data(), 0, state.status.size(), stream.get()),
               kReset);
  require_cuda(cudaMemsetAsync(state.row_validation_status.data(), 0,
                               state.row_validation_status.size(), stream.get()),
               kReset);
  clear(state.selected_domain_owners);
  if (state.extrema.size() == 0) return;
  if (auto const status = cugeo_geometry_cudf_launch_reset_knn_extrema(
          static_cast<std::uint64_t*>(state.extrema.data()),
          static_cast<std::uint64_t>(state.keys->num_rows()), state.fold == GroupFold::maximum,
          reinterpret_cast<void*>(stream.get()));
      status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(status, "reset point-region KNN AVG state");
  }
}

void finalize_selected_averages(GroupState& state,
                                std::int32_t const* selected,
                                std::uint64_t count, double* averages,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref scratch)
{
  auto const groups = static_cast<std::uint64_t>(state.keys->num_rows());
  auto* const status = static_cast<std::uint32_t*>(state.status.data());
  auto const* const counts = static_cast<double const*>(state.counts.data());
  if (state.extrema.size() != 0) {
    auto const launch = cugeo_geometry_cudf_launch_select_knn_extrema(
        static_cast<std::uint64_t const*>(state.extrema.data()), counts,
        groups, selected, count, averages, status,
        reinterpret_cast<void*>(stream.get()));
    if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      throw StatusError(launch, "launch point-region KNN extremum selection");
    }
    return;
  }
  if (state.exact.has_value()) {
    auto const all = state.exact->averages(counts, stream, scratch);
    select_exact_averages(all->view().data<double>(), counts, groups, selected,
                          count, averages, status, stream);
    // `all` is freed stream-ordered after the selection.
    return;
  }
  auto const launch = cugeo_geometry_cudf_launch_finalize_selected_postgresql_float8_average(
      counts, static_cast<double const*>(state.sums.data()), groups, selected,
      count, averages, status, reinterpret_cast<void*>(stream.get()));
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "launch point-region KNN AVG finalization");
  }
}

namespace {

// Whether a key repeats, decided by a radix sort when the keys are one
// column whose equality is bitwise (integers, chrono, DECIMAL32/64); nullopt
// otherwise. A NULL row's payload bits are arbitrary, so a repetition among
// keys with one NULL is left undecided.
std::optional<bool> sorted_key_repetition(::cudf::table_view const& keys,
                                          ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref resource)
{
  if (keys.num_columns() != 1) return std::nullopt;
  auto const& column = keys.column(0);
  auto const type = column.type();
  if (!::cudf::is_integral_not_bool(type) && !::cudf::is_chrono(type) &&
      type.id() != ::cudf::type_id::DECIMAL32 &&
      type.id() != ::cudf::type_id::DECIMAL64) {
    return std::nullopt;
  }
  auto const nulls = column.null_count();
  if (nulls > 1) return true;
  auto const width = static_cast<std::uint32_t>(::cudf::size_of(type));
  auto const rows = static_cast<std::uint64_t>(column.size());
  auto* const cuda_stream = reinterpret_cast<void*>(stream.get());
  std::uint64_t scratch_bytes{};
  auto launch = cugeo_geometry_cudf_query_knn_key_repetition_scratch(width, rows,
                                                       &scratch_bytes,
                                                       cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      scratch_bytes > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : launch,
                      "query point-region KNN key repetition scratch");
  }
  rmm::device_buffer sorted{checked_multiply(rows, width,
                                             "point-region KNN sorted keys"),
                            stream, resource};
  rmm::device_buffer scratch{static_cast<std::size_t>(scratch_bytes), stream,
                             resource};
  rmm::device_buffer repeated{sizeof(std::uint32_t), stream, resource};
  launch = cugeo_geometry_cudf_launch_find_knn_key_repetition(
      column.head<char>() +
          static_cast<std::size_t>(column.offset()) * width,
      width, rows, sorted.data(), static_cast<std::uint32_t*>(repeated.data()),
      scratch.data(), scratch_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "find point-region KNN key repetition");
  }
  if (read_device_u32(repeated.data(), stream,
                      "read point-region KNN key repetition") == 0) {
    return false;
  }
  return nulls == 0 ? std::optional<bool>{true} : std::nullopt;
}

// Groups of one non-NULL key column whose equality is bitwise, labelled in
// key order by a radix sort; nullopt for any other key table.
std::optional<std::pair<std::unique_ptr<::cudf::table>, rmm::device_buffer>>
sorted_key_groups(::cudf::table_view const& keys, ::cuda::stream_ref stream,
                  rmm::device_async_resource_ref resource)
{
  if (keys.num_columns() != 1 || keys.column(0).null_count() != 0) {
    return std::nullopt;
  }
  auto const& column = keys.column(0);
  auto const type = column.type();
  if (!::cudf::is_integral_not_bool(type) && !::cudf::is_chrono(type) &&
      type.id() != ::cudf::type_id::DECIMAL32 &&
      type.id() != ::cudf::type_id::DECIMAL64) {
    return std::nullopt;
  }
  auto const width = static_cast<std::uint32_t>(::cudf::size_of(type));
  auto const rows = static_cast<std::uint64_t>(column.size());
  auto* const cuda_stream = reinterpret_cast<void*>(stream.get());
  std::uint64_t scratch_bytes{};
  auto launch = cugeo_geometry_cudf_query_knn_sorted_labels_scratch(width, rows,
                                                      &scratch_bytes,
                                                      cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS ||
      scratch_bytes > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(launch == CUGEO_GEOMETRY_CUDF_SUCCESS ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : launch,
                      "query point-region KNN sorted label scratch");
  }
  auto const row_bytes = checked_multiply(rows, sizeof(std::int32_t),
                                          "point-region KNN sorted rows");
  rmm::device_buffer sorted{checked_multiply(rows, width,
                                             "point-region KNN sorted keys"),
                            stream, resource};
  rmm::device_buffer row_buffer{row_bytes, stream, resource};
  rmm::device_buffer sorted_rows{row_bytes, stream, resource};
  rmm::device_buffer heads{row_bytes, stream, resource};
  rmm::device_buffer labels{row_bytes, stream, resource};
  auto first_rows = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(rows), ::cudf::mask_state::UNALLOCATED,
      stream, resource);
  rmm::device_buffer scratch{static_cast<std::size_t>(scratch_bytes), stream,
                             resource};
  launch = cugeo_geometry_cudf_launch_label_knn_sorted_keys(
      column.head<char>() + static_cast<std::size_t>(column.offset()) * width,
      width, rows, sorted.data(), static_cast<std::int32_t*>(row_buffer.data()),
      static_cast<std::int32_t*>(sorted_rows.data()),
      static_cast<std::int32_t*>(heads.data()),
      static_cast<std::int32_t*>(labels.data()),
      first_rows->mutable_view().data<std::int32_t>(), scratch.data(),
      scratch_bytes, cuda_stream);
  if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(launch, "label point-region KNN sorted keys");
  }
  auto const groups = read_device_u32(
      static_cast<std::int32_t const*>(heads.data()) + (rows - 1), stream,
      "read point-region KNN sorted group count");
  if (groups == 0 || groups > rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN sorted group count");
  }
  auto const representatives = ::cudf::slice(
      first_rows->view(), {0, static_cast<::cudf::size_type>(groups)}, stream);
  auto distinct = cudf_compat::gather(
      keys, representatives.front(), ::cudf::out_of_bounds_policy::DONT_CHECK,
      ::cudf::negative_index_policy::NOT_ALLOWED, stream, resource, resource);
  return std::pair{std::move(distinct), std::move(labels)};
}

}

std::unique_ptr<GroupState> build_group_state(
    PointRegionKnnAverageTopKRequest const& request,
    bool track_selected_domains, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  if (request.query_rows == 0) return nullptr;
  auto const& keys = *request.query_group_keys;

  // Every SQL group is a single query row exactly when no key repeats
  // (NULL equals NULL). The row is then its own group label and needs no
  // distinct-key table.
  auto repeated = sorted_key_repetition(keys, stream, resource);
  if (repeated.value_or(false)) {
    if (auto sorted = sorted_key_groups(keys, stream, resource);
        sorted.has_value()) {
      auto state = std::make_unique<GroupState>(
          std::move(sorted->first), request.query_rows,
          track_selected_domains, group_fold(request), stream, resource);
      reset_group_state(*state, stream);
      require_cuda(cudaMemcpyAsync(state->labels.data(), sorted->second.data(),
                                   state->labels.size(), cudaMemcpyDeviceToDevice, stream.get()),
                   "copy point-region KNN sorted labels");
      return state;
    }
  }
  std::optional<FlatKeyGroups> hashed;
  if (repeated.value_or(true)) {
    hashed = group_flat_keys(keys, stream, resource);
  }
  if (!hashed.has_value() || hashed->groups == request.query_rows) {
    auto state = std::make_unique<GroupState>(
        std::make_unique<::cudf::table>(keys, stream, resource),
        request.query_rows, track_selected_domains, group_fold(request),
        stream, resource);
    reset_group_state(*state, stream);
    auto const launch = cugeo_geometry_cudf_launch_fill_knn_identity_labels(
        static_cast<std::int32_t*>(state->labels.data()), request.query_rows,
        reinterpret_cast<void*>(stream.get()));
    if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      throw StatusError(launch, "launch point-region KNN identity labels");
    }
    return state;
  }

  ::cudf::column_view const first_rows{
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(hashed->groups),
      hashed->first_rows.data(), nullptr, 0};
  auto state = std::make_unique<GroupState>(
      cudf_compat::gather(keys, first_rows,
                          ::cudf::out_of_bounds_policy::DONT_CHECK,
                          ::cudf::negative_index_policy::NOT_ALLOWED, stream,
                          resource, resource),
      request.query_rows, track_selected_domains, group_fold(request),
      stream, resource);
  reset_group_state(*state, stream);
  require_cuda(cudaMemcpyAsync(state->labels.data(), hashed->labels.data(), state->labels.size(),
                               cudaMemcpyDeviceToDevice, stream.get()),
               "copy point-region KNN group labels");
  return state;
}

}

namespace {

cugeo_geometry_cuda_status real_geometry_info(void*, cugeo_geometry_cuda_context* context,
                                cugeo_geometry_cuda_geometry* geometry,
                                cugeo_geometry_cuda_geometry_info* output,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_geometry_get_info(context, geometry, output, diagnostic);
}

cugeo_geometry_cuda_status real_index_info(void*, cugeo_geometry_cuda_index* index,
                             cugeo_geometry_cuda_index_info* output,
                             cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_index_get_info(index, output, diagnostic);
}

cugeo_geometry_cuda_status real_cursor_create(
    void*, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
    cugeo_geometry_cuda_index* index, cugeo_geometry_cuda_point_region_nearest_request const* request,
    cugeo_geometry_cuda_point_region_nearest_cursor** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_nearest_cursor_create(
      context, points, index, request, output, stats, diagnostic);
}

cugeo_geometry_cuda_status real_cursor_create_selected_device(
    void*, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
    cugeo_geometry_cuda_index* index, cugeo_geometry_cuda_point_region_nearest_request const* request,
    cugeo_geometry_cuda_cuda_row_selection_desc const* selection,
    cugeo_geometry_cuda_point_region_nearest_cursor** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
      context, points, index, request, selection, output, stats, diagnostic);
}

void real_cursor_release(void*,
                         cugeo_geometry_cuda_point_region_nearest_cursor* cursor) noexcept
{
  cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

cugeo_geometry_cuda_status real_cursor_next(void*,
                              cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
                              std::uint64_t capacity, cugeo_geometry_cuda_result** output,
                              cugeo_geometry_cuda_stats* stats,
                              cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, capacity, output,
                                                 stats, diagnostic);
}

cugeo_geometry_cuda_status real_cursor_cancel(void*,
                                cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_nearest_cursor_cancel(cursor, diagnostic);
}

cugeo_geometry_cuda_status real_cursor_info(
    void*, cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
    cugeo_geometry_cuda_point_region_nearest_cursor_info* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, output,
                                                     diagnostic);
}

cugeo_geometry_cuda_status real_cursor_telemetry(
    void*, cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, output,
                                                          diagnostic);
}

cugeo_geometry_cuda_status real_upper_cursor_create(
    void*, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
    cugeo_geometry_cuda_index* index, cugeo_geometry_cuda_point_region_knn_bound_request const* request,
    cugeo_geometry_cuda_cuda_row_selection_desc const* selection,
    cugeo_geometry_cuda_point_region_knn_bound_cursor** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  if (selection != nullptr) {
    return cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
        context, points, index, request, selection, output, stats,
        diagnostic);
  }
  return cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
      context, points, index, request, output, stats, diagnostic);
}

void real_upper_cursor_release(
    void*, cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor) noexcept
{
  cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
}

cugeo_geometry_cuda_status real_upper_cursor_next(
    void*, cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor,
    std::uint64_t capacity, cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
      cursor, capacity, output, stats, diagnostic);
}

cugeo_geometry_cuda_status real_upper_cursor_cancel(
    void*, cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_knn_bound_cursor_cancel(cursor, diagnostic);
}

cugeo_geometry_cuda_status real_upper_cursor_info(
    void*, cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_info* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(cursor, output,
                                                          diagnostic);
}

cugeo_geometry_cuda_status real_upper_cursor_telemetry(
    void*, cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
      cursor, output, diagnostic);
}

void real_result_release(void*, cugeo_geometry_cuda_result* result) noexcept
{
  cugeo_geometry_cuda_result_release(result);
}

cugeo_geometry_cuda_status real_result_info(void*, cugeo_geometry_cuda_result* result,
                              cugeo_geometry_cuda_result_info* output,
                              cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_result_get_info(result, output, diagnostic);
}

cugeo_geometry_cuda_status real_borrow_pairs(
    void*, cugeo_geometry_cuda_result* result, CUstream stream,
    cugeo_geometry_cuda_cuda_point_region_nearest_result_view* output,
    cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device(
      result, stream, output, lease, diagnostic);
}

cugeo_geometry_cuda_status real_borrow_upper(
    void*, cugeo_geometry_cuda_result* result, CUstream stream,
    cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view* output,
    cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_result_borrow_point_region_knn_bound_device(
      result, stream, output, lease, diagnostic);
}

cugeo_geometry_cuda_status real_lease_release(void*, cugeo_geometry_cuda_device_lease* lease,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_device_lease_release(lease, diagnostic);
}

PointRegionKnnSpatialOps const kRealOps{
    real_geometry_info, real_index_info,   real_cursor_create,
    real_cursor_create_selected_device, real_cursor_release,
    real_cursor_next,  real_cursor_cancel, real_cursor_info,
    real_cursor_telemetry, real_upper_cursor_create,
    real_upper_cursor_release, real_upper_cursor_next,
    real_upper_cursor_cancel, real_upper_cursor_info,
    real_upper_cursor_telemetry, real_result_release, real_result_info,
    real_borrow_pairs, real_borrow_upper, real_lease_release, nullptr};

}

PointRegionKnnSpatialOps const& real_point_region_knn_spatial_ops() noexcept
{
  return kRealOps;
}

PointRegionKnnAverageTopKPreflight
preflight_point_region_knn_average_top_k(
    PointRegionKnnAverageTopKRequest const& request)
{
  if (request.spatial_context == nullptr || request.query_points == nullptr ||
      request.target_regions == nullptr || request.target_index == nullptr ||
      request.query_group_keys == nullptr || request.group_key_arity == 0 ||
      request.query_group_keys->num_columns() !=
          static_cast<::cudf::size_type>(request.group_key_arity) ||
      request.query_group_keys->num_rows() < 0 ||
      static_cast<std::uint64_t>(request.query_group_keys->num_rows()) !=
          request.query_rows ||
      request.distance_mode != CUGEO_GEOMETRY_CUDA_KNN_PLANAR ||
      request.k == 0 ||
      request.k > static_cast<std::uint64_t>(
                      std::numeric_limits<std::int32_t>::max()) ||
      request.page_capacity == 0 || request.query_rows > kMaximumRows ||
      request.target_rows > kMaximumRows ||
      request.page_capacity > kMaximumRows || request.limit > kMaximumRows ||
      !identity_nonzero(request.query_domain) ||
      !identity_nonzero(request.target_domain) ||
      request.cuda_context == nullptr || request.device_ordinal < 0 ||
      request.provider == 0 ||
      (!request.key_orders.empty() &&
       request.key_orders.size() != request.group_key_arity)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "point-region KNN average TopK request");
  }
  for (auto const& column : *request.query_group_keys) {
    if (::cudf::is_nested(column.type())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "point-region KNN nested group key");
    }
  }
  if (auto const* plan = request.cursor_drain_plan; plan != nullptr) {
    if ((plan->domain_count != 1 && plan->domain_count != 2) ||
        (plan->domain_count == 1 &&
         plan->assurance != PointRegionKnnCursorDrainAssurance::none) ||
        (plan->domain_count == 2 &&
         plan->assurance != PointRegionKnnCursorDrainAssurance::
                                selected_domains_disjoint)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "point-region KNN selected cursor plan");
    }
    std::uint64_t selected_rows{};
    for (std::uint32_t run = 0; run < plan->domain_count; ++run) {
      auto const& domain = plan->domains[run];
      auto const* selection = domain.selection;
      if (selection == nullptr || domain.first_query != 0 ||
          domain.query_count != selection->count ||
          selection->struct_size != sizeof(*selection) ||
          selection->flags != 0 || selection->reserved0 != 0 ||
          selection->reserved1 != 0 ||
          selection->count > request.query_rows ||
          selection->count >
              std::numeric_limits<std::uint64_t>::max() /
                  sizeof(std::uint64_t) ||
          selection->rows_bytes !=
              selection->count * sizeof(std::uint64_t) ||
          (selection->count != 0 && selection->rows == nullptr) ||
          selection->cuda_context != request.cuda_context ||
          selection->device_ordinal != request.device_ordinal ||
          std::any_of(std::begin(selection->reserved),
                      std::end(selection->reserved),
                      [](std::uint64_t value) { return value != 0; })) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                          "point-region KNN selected cursor domain");
      }
      selected_rows = checked_add(
          selected_rows, selection->count,
          "point-region KNN selected query row count");
    }
    if (selected_rows > request.query_rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "point-region KNN selected row count");
    }
  }
  auto const maximum_pairs = checked_multiply(
      request.query_rows, std::min(request.k, request.target_rows),
      "point-region KNN pair bound");
  return {
      static_cast<std::int32_t>(request.query_rows),
      static_cast<std::int32_t>(request.target_rows),
      static_cast<std::int32_t>(request.page_capacity),
      maximum_pairs,
  };
}

::cudf::table_view PointRegionKnnAverageTopKResult::view() const
{
  if (table_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "missing point-region KNN result");
  }
  return table_->view();
}

std::unique_ptr<::cudf::table>
PointRegionKnnAverageTopKResult::release_table() noexcept
{
  return std::move(table_);
}

}
