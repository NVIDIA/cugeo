// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_knn_average_top_k_internal.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "cudf_compat.hpp"
#include "ordered_limit.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "zeroing_device_resource.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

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
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::point_region_knn_average {
namespace {

CheckedGatherRequest gather_request(
    PointRegionKnnAverageTopKRequest const& request, std::uint64_t rows,
    std::uint64_t const* map)
{
  CheckedGatherRequest gather{};
  gather.source_rows = request.query_rows;
  gather.map_rows = rows;
  gather.result_rows = rows;
  gather.map_value_bytes = checked_multiply(
      rows, sizeof(std::uint64_t), "point-region KNN gather extent");
  gather.map_values = reinterpret_cast<std::uintptr_t>(map);
  gather.map_index_type = CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED64;
  gather.source_side = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT;
  gather.map_side = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT;
  gather.source_domain = request.query_domain;
  gather.map_domain = request.query_domain;
  return gather;
}

void validate_provider_telemetry(
    PointRegionKnnAverageTopKRequest const& request,
    PointRegionKnnCursorDomain const& domain,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry const& provider,
    std::uint64_t cursor_pages, std::uint64_t cursor_emitted,
    std::uint64_t cursor_maximum_page_rows,
    std::uint64_t expected_index_reuse,
    PointRegionKnnAverageTopKTelemetry& telemetry)
{
  auto const maximum_cursor_pairs = checked_multiply(
      domain.query_count, std::min(request.k, request.target_rows),
      "point-region KNN cursor pair bound");
  if (provider.provider != request.provider ||
      provider.distance_mode != request.distance_mode ||
      provider.first_query != domain.first_query ||
      provider.query_count != domain.query_count || provider.k != request.k ||
      provider.index_preparation_count != 1 ||
      provider.index_reuse_count != expected_index_reuse ||
      provider.completed_query_rows != domain.query_count ||
      provider.null_query_rows > domain.query_count ||
      provider.empty_query_rows >
          domain.query_count - provider.null_query_rows ||
      provider.emitted_pairs != cursor_emitted ||
      provider.emitted_pairs > maximum_cursor_pairs ||
      provider.maximum_emitted_page_rows != cursor_maximum_page_rows ||
      provider.requested_pair_capacity > request.page_capacity ||
      provider.effective_pair_capacity > request.page_capacity ||
      provider.exhaustive_rounds > provider.radius_rounds ||
      provider.bbox_candidate_pairs > provider.tree_node_visits ||
      provider.refinement_pairs > provider.bbox_candidate_pairs ||
      provider.finite_distance_pairs > provider.refinement_pairs ||
      provider.emitted_pairs > provider.finite_distance_pairs ||
      (cursor_pages == 0 &&
       (provider.requested_pair_capacity != 0 ||
        provider.effective_pair_capacity != 0 ||
        provider.maximum_emitted_page_rows != 0))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN provider telemetry mismatch");
  }

  auto& aggregate = telemetry.provider;
  if (aggregate.struct_size == 0) {
    aggregate = provider;
    aggregate.first_query = 0;
    aggregate.query_count = 0;
    aggregate.requested_pair_capacity = 0;
    aggregate.effective_pair_capacity = 0;
    aggregate.maximum_emitted_page_rows = 0;
    aggregate.admitted_query_tile_rows = 0;
    aggregate.completed_query_rows = 0;
    aggregate.query_tiles = 0;
    aggregate.radius_rounds = 0;
    aggregate.exhaustive_rounds = 0;
    aggregate.tree_node_visits = 0;
    aggregate.bbox_candidate_pairs = 0;
    aggregate.refinement_pairs = 0;
    aggregate.finite_distance_pairs = 0;
    aggregate.emitted_pairs = 0;
    aggregate.null_query_rows = 0;
    aggregate.empty_query_rows = 0;
    aggregate.cursor_launches = 0;
    aggregate.logical_workspace_peak_bytes = 0;
    aggregate.physical_workspace_peak_bytes = 0;
  } else if (aggregate.provider != provider.provider ||
             aggregate.distance_mode != provider.distance_mode ||
             aggregate.k != provider.k ||
             aggregate.index_preparation_count !=
                 provider.index_preparation_count ||
             aggregate.retained_index_bytes != provider.retained_index_bytes ||
             aggregate.inactive_target_rows != provider.inactive_target_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN provider telemetry changed");
  }

  aggregate.query_count = checked_add(
      aggregate.query_count, provider.query_count,
      "point-region KNN provider query count");
  aggregate.index_reuse_count = provider.index_reuse_count;
  aggregate.requested_pair_capacity = std::max(
      aggregate.requested_pair_capacity, provider.requested_pair_capacity);
  aggregate.effective_pair_capacity = std::max(
      aggregate.effective_pair_capacity, provider.effective_pair_capacity);
  aggregate.maximum_emitted_page_rows =
      std::max(aggregate.maximum_emitted_page_rows,
               provider.maximum_emitted_page_rows);
  aggregate.admitted_query_tile_rows =
      std::max(aggregate.admitted_query_tile_rows,
               provider.admitted_query_tile_rows);
  aggregate.completed_query_rows = checked_add(
      aggregate.completed_query_rows, provider.completed_query_rows,
      "point-region KNN provider completed query rows");
  aggregate.query_tiles = checked_add(
      aggregate.query_tiles, provider.query_tiles,
      "point-region KNN provider query tiles");
  aggregate.radius_rounds = checked_add(
      aggregate.radius_rounds, provider.radius_rounds,
      "point-region KNN provider radius rounds");
  aggregate.exhaustive_rounds = checked_add(
      aggregate.exhaustive_rounds, provider.exhaustive_rounds,
      "point-region KNN provider exhaustive rounds");
  aggregate.tree_node_visits = checked_add(
      aggregate.tree_node_visits, provider.tree_node_visits,
      "point-region KNN provider tree node visits");
  aggregate.bbox_candidate_pairs = checked_add(
      aggregate.bbox_candidate_pairs, provider.bbox_candidate_pairs,
      "point-region KNN provider bbox candidate pairs");
  aggregate.refinement_pairs = checked_add(
      aggregate.refinement_pairs, provider.refinement_pairs,
      "point-region KNN provider refinement pairs");
  aggregate.finite_distance_pairs = checked_add(
      aggregate.finite_distance_pairs, provider.finite_distance_pairs,
      "point-region KNN provider finite distance pairs");
  aggregate.emitted_pairs = checked_add(
      aggregate.emitted_pairs, provider.emitted_pairs,
      "point-region KNN provider emitted pairs");
  aggregate.null_query_rows = checked_add(
      aggregate.null_query_rows, provider.null_query_rows,
      "point-region KNN provider null query rows");
  aggregate.empty_query_rows = checked_add(
      aggregate.empty_query_rows, provider.empty_query_rows,
      "point-region KNN provider empty query rows");
  aggregate.cursor_launches = checked_add(
      aggregate.cursor_launches, provider.cursor_launches,
      "point-region KNN provider cursor launches");
  aggregate.logical_workspace_peak_bytes = std::max(
      aggregate.logical_workspace_peak_bytes,
      provider.logical_workspace_peak_bytes);
  aggregate.physical_workspace_peak_bytes = std::max(
      aggregate.physical_workspace_peak_bytes,
      provider.physical_workspace_peak_bytes);
}

}

// Repeated calls may share one index and GroupState only when the orchestrator
// has proved that no SQL group occurs in more than one selected domain (for
// Q12, injective group keys plus disjoint selections). Without that proof the
// PostgreSQL Float8 transition must use the exhaustive occurrence order.
void drain_point_region_knn_cursor(
    PointRegionKnnAverageTopKRequest const& request,
    PointRegionKnnAverageTopKPreflight const& checked,
    PointRegionKnnCursorDomain const& domain,
    cugeo_geometry_cuda_geometry_info const& query_info, cugeo_geometry_cuda_index_info const& index_info,
    cugeo_geometry_cuda_index* index, GroupState* group_state, std::uint64_t& capacity,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    rmm::device_async_resource_ref scratch_resource,
    CheckedGatherLifetimeOps const& gather_lifetime,
    PointRegionKnnLeaseQuarantine const& lease_quarantine,
    PointRegionKnnSpatialOps const& spatial_ops,
    NativeRelationalOps const& relational_ops,
    std::uint64_t expected_index_reuse, std::uint32_t domain_ordinal,
    PointRegionKnnAverageTopKTelemetry& telemetry)
{
  // A page never holds more pairs than this domain can emit: a larger
  // request only makes the provider allocate a page it never fills. A
  // capacity halving still carries over to later domains.
  auto const nearest = std::min<std::uint64_t>(request.k, request.target_rows);
  auto page_capacity = nearest == 0 || domain.query_count > capacity / nearest
                           ? capacity
                           : domain.query_count * nearest;
  page_capacity = std::max<std::uint64_t>(1, page_capacity);
  auto cursor_request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
  cursor_request.distance_mode = request.distance_mode;
  cursor_request.first_query = domain.first_query;
  cursor_request.query_count = domain.query_count;
  cursor_request.k = request.k;
  cursor_request.expected_query_identity = query_info.identity;
  cursor_request.expected_region_identity = index_info.region_identity;

  CursorOwner cursor{cursor_owner_ops(spatial_ops)};
  auto spatial_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  cursor.acquire(
      [&](cugeo_geometry_cuda_point_region_nearest_cursor** value,
          cugeo_geometry_cuda_diagnostic* acquire_diagnostic) noexcept {
        if (domain.selection != nullptr) {
          return spatial_ops.cursor_create_selected_device(
              spatial_ops.state, request.spatial_context,
              request.query_points, index, &cursor_request,
              domain.selection, value, &spatial_stats, acquire_diagnostic);
        }
        return spatial_ops.cursor_create(
            spatial_ops.state, request.spatial_context,
            request.query_points, index, &cursor_request, value,
            &spatial_stats, acquire_diagnostic);
      },
      domain.selection == nullptr
          ? "create contiguous point-region KNN cursor"
          : "create selected point-region KNN cursor");
  // The selected provider authenticates the device span and retains its own
  // row-ID copy during create; this consumer never dereferences that span.
  observe_stats(telemetry, spatial_stats);

  auto initial_cursor_info =
      cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(spatial_ops.cursor_info(
                      spatial_ops.state, cursor.get(), &initial_cursor_info,
                      &diagnostic),
                  diagnostic, "inspect initial point-region KNN cursor");
  if ((initial_cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
       initial_cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) ||
      initial_cursor_info.batches != 0 ||
      initial_cursor_info.completed_query_rows > domain.query_count ||
      initial_cursor_info.emitted_rows != 0 ||
      (initial_cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
       (initial_cursor_info.terminal_status != CUGEO_GEOMETRY_CUDA_SUCCESS ||
        initial_cursor_info.completed_query_rows != domain.query_count))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "malformed initial point-region KNN cursor");
  }
  auto const cursor_initially_done =
      initial_cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
  if (cursor_initially_done) {
    cursor.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, true, diagnostic,
                     "mark initial point-region KNN cursor done");
  }

  auto previous_completed = initial_cursor_info.completed_query_rows;
  auto previous_emitted = initial_cursor_info.emitted_rows;
  auto previous_submissions = initial_cursor_info.submitted_launches;
  std::uint64_t cursor_pages{};
  std::uint64_t cursor_retries{};
  std::uint64_t cursor_next_calls{};
  std::uint64_t cursor_maximum_page_rows{};

  LeaseOwner reusable_lease{lease_owner_ops(spatial_ops),
                            lease_owner_quarantine(lease_quarantine)};
  try {
    auto cursor_finished = cursor_initially_done;
    while (!cursor_finished) {
      cugeo_geometry_cuda_result* page_value{};
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      spatial_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
      cursor_next_calls = checked_add(
          cursor_next_calls, 1,
          "point-region KNN cursor next call count");
      telemetry.cursor_next_calls = checked_add(
          telemetry.cursor_next_calls, 1,
          "point-region KNN aggregate cursor next call count");
      auto const status = spatial_ops.cursor_next(
          spatial_ops.state, cursor.get(), page_capacity, &page_value,
          &spatial_stats, &diagnostic);
      ResultOwner page{result_owner_ops(spatial_ops), page_value};
      if (status == CUGEO_GEOMETRY_CUDA_CAPACITY && page.get() == nullptr) {
        auto retry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
        auto retry_diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        require_spatial(spatial_ops.cursor_info(
                            spatial_ops.state, cursor.get(), &retry,
                            &retry_diagnostic),
                        retry_diagnostic,
                        "inspect retryable point-region KNN capacity");
        if (retry.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE ||
            retry.completed_query_rows != previous_completed ||
            retry.emitted_rows != previous_emitted ||
            retry.submitted_launches != previous_submissions ||
            page_capacity == 1) {
          require_spatial(status, diagnostic,
                          "terminal point-region KNN capacity failure");
        }
        page_capacity = std::max<std::uint64_t>(1, page_capacity / 2);
        capacity = std::min(capacity, page_capacity);
        cursor_retries = checked_add(
            cursor_retries, 1,
            "point-region KNN cursor capacity retry count");
        telemetry.capacity_retries = checked_add(
            telemetry.capacity_retries, 1,
            "point-region KNN aggregate capacity retry count");
        continue;
      }
      require_spatial(status, diagnostic,
                      "advance point-region KNN cursor");
      if (page.get() == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "missing point-region KNN page");
      }
      observe_stats(telemetry, spatial_stats);

      auto page_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      require_spatial(spatial_ops.result_info(
                          spatial_ops.state, page.get(), &page_info,
                          &diagnostic),
                      diagnostic, "inspect point-region KNN page");
      if (page_info.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS ||
          page_info.provider != request.provider ||
          page_info.length > page_capacity ||
          page_info.capacity < page_info.length) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "malformed point-region KNN page");
      }
      cursor_pages = checked_add(cursor_pages, 1,
                                 "point-region KNN cursor page count");
      telemetry.pages = checked_add(telemetry.pages, 1,
                                    "point-region KNN aggregate page count");
      cursor_maximum_page_rows =
          std::max(cursor_maximum_page_rows, page_info.length);
      telemetry.maximum_page_rows =
          std::max(telemetry.maximum_page_rows, page_info.length);
      telemetry.neighbor_occurrences = checked_add(
          telemetry.neighbor_occurrences, page_info.length,
          "point-region KNN emitted pair count");
      telemetry.emitted_rows = checked_add(
          telemetry.emitted_rows, page_info.length,
          "point-region KNN emitted row count");
      // Each query row is evaluated once, except the seed rows a fallback
      // discarded before its exhaustive pass.
      auto const maximum_physical_pairs = checked_add(
          checked.maximum_pairs,
          checked_multiply(telemetry.discarded_exact_query_rows,
                           std::min(request.k, request.target_rows),
                           "point-region KNN fallback seed pair bound"),
          "point-region KNN physical pair bound");
      if (telemetry.neighbor_occurrences > maximum_physical_pairs) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "point-region KNN pair bound exceeded");
      }

      auto cursor_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      require_spatial(spatial_ops.cursor_info(
                          spatial_ops.state, cursor.get(), &cursor_info,
                          &diagnostic),
                      diagnostic, "inspect point-region KNN cursor");
      auto const expected_cursor_emitted = checked_add(
          previous_emitted, page_info.length,
          "point-region KNN cursor emitted rows");
      if ((cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
           cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) ||
          cursor_info.batches != cursor_pages ||
          cursor_info.completed_query_rows < previous_completed ||
          cursor_info.completed_query_rows > domain.query_count ||
          cursor_info.emitted_rows != expected_cursor_emitted ||
          cursor_info.submitted_launches < previous_submissions) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "malformed point-region KNN cursor progress");
      }
      auto const cursor_emitted = cursor_info.emitted_rows;
      if (page_info.length == 0 &&
          cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
        telemetry.empty_active_pages = checked_add(
            telemetry.empty_active_pages, 1,
            "point-region KNN empty active page count");
      } else if (page_info.length == 0) {
        telemetry.empty_terminal_pages = checked_add(
            telemetry.empty_terminal_pages, 1,
            "point-region KNN empty terminal page count");
      } else {
        telemetry.nonempty_pages = checked_add(
            telemetry.nonempty_pages, 1,
            "point-region KNN nonempty page count");
      }
      if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
          cursor_info.completed_query_rows == previous_completed &&
          cursor_emitted == previous_emitted &&
          cursor_info.submitted_launches == previous_submissions) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "point-region KNN cursor made no progress");
      }
      previous_completed = cursor_info.completed_query_rows;
      previous_emitted = cursor_emitted;
      previous_submissions = cursor_info.submitted_launches;

      if (page_info.length != 0) {
        auto pair_view =
            cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_nearest_result_view>();
        LeaseOwner lease{std::move(reusable_lease)};
        lease.acquire(
            [&](cugeo_geometry_cuda_device_lease** value,
                cugeo_geometry_cuda_diagnostic* acquire_diagnostic) noexcept {
              return spatial_ops.borrow_pairs(
                  spatial_ops.state, page.get(),
                  reinterpret_cast<CUstream>(execution_stream.get()),
                  &pair_view, value, acquire_diagnostic);
            },
            "borrow point-region KNN page device data");
        if (pair_view.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS ||
            pair_view.provider != request.provider ||
            pair_view.length != page_info.length ||
            pair_view.capacity < pair_view.length ||
            pair_view.cuda_context != request.cuda_context ||
            pair_view.device_ordinal != request.device_ordinal ||
            pair_view.query_rows == nullptr ||
            pair_view.target_rows == nullptr ||
            pair_view.distances == nullptr) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "malformed point-region KNN device lease");
        }

        if (group_state == nullptr) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "point-region KNN page without groups");
        }
        auto launch = cugeo_geometry_cudf_launch_validate_knn_page_rows(
            pair_view.query_rows, pair_view.target_rows, pair_view.length,
            request.query_rows, request.target_rows,
            static_cast<std::uint32_t*>(
                group_state->row_validation_status.data()),
            reinterpret_cast<void*>(execution_stream.get()));
        if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
          throw StatusError(launch,
                            "launch point-region KNN row validation");
        }
        if (read_device_u32(group_state->row_validation_status.data(),
                            execution_stream,
                            "read point-region KNN row validation") != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                            "point-region KNN provider row identity");
        }
        if (domain_ordinal != 0) {
          launch = cugeo_geometry_cudf_launch_validate_knn_selected_domain_ownership(
              pair_view.query_rows, pair_view.length, domain_ordinal,
              static_cast<std::uint32_t*>(
                  group_state->selected_domain_owners.data()),
              static_cast<std::uint32_t*>(
                  group_state->row_validation_status.data()),
              reinterpret_cast<void*>(execution_stream.get()));
          if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
            throw StatusError(
                launch,
                "launch point-region KNN selected domain ownership");
          }
          if (read_device_u32(
                  group_state->row_validation_status.data(), execution_stream,
                  "read point-region KNN selected domain ownership") != 0) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                              "point-region KNN selected domain overlap");
          }
        }
        ::cudf::column_view const all_labels{
            ::cudf::data_type{::cudf::type_id::INT32}, checked.query_rows,
            group_state->labels.data(), nullptr, 0};
        ::cudf::table_view const all_label_table{{all_labels}};
        telemetry.checked_gather_calls = checked_add(
            telemetry.checked_gather_calls, 1,
            "point-region KNN checked-gather call count");
        telemetry.checked_gather_rows = checked_add(
            telemetry.checked_gather_rows, pair_view.length,
            "point-region KNN checked-gather row count");
        auto gathered_labels = execute_checked_gather(
            gather_request(request, pair_view.length, pair_view.query_rows),
            &all_label_table, execution_stream, query_resource,
            relational_ops, gather_lifetime);
        auto* label_table =
            static_cast<::cudf::table*>(gathered_labels.owner());
        if (label_table == nullptr || label_table->num_columns() != 1 ||
            label_table->num_rows() !=
                static_cast<::cudf::size_type>(pair_view.length)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "point-region KNN gathered label shape");
        }
        ::cudf::column_view const distances{
            ::cudf::data_type{::cudf::type_id::FLOAT64},
            static_cast<::cudf::size_type>(pair_view.length),
            pair_view.distances, nullptr, 0};
        if (group_state->extrema.size() != 0) {
          launch = cugeo_geometry_cudf_launch_fold_knn_extrema(
              label_table->view().column(0).data<std::int32_t>(),
              distances.data<double>(), pair_view.length,
              static_cast<std::uint64_t>(group_state->keys->num_rows()),
              group_state->fold == GroupFold::maximum,
              static_cast<double*>(group_state->counts.data()),
              static_cast<std::uint64_t*>(group_state->extrema.data()),
              static_cast<std::uint32_t*>(group_state->status.data()),
              reinterpret_cast<void*>(execution_stream.get()));
          if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
            throw StatusError(launch, "launch point-region KNN extremum fold");
          }
        } else if (group_state->exact.has_value()) {
          // Exact addition needs no order: the provider's pairs are already
          // grouped by query row, which keeps the digit runs short.
          group_state->exact->append(
              label_table->view().column(0).data<std::int32_t>(),
              distances.data<double>(), pair_view.length,
              static_cast<double*>(group_state->counts.data()),
              static_cast<std::uint32_t*>(group_state->status.data()),
              execution_stream, scratch_resource);
        } else {
          auto ordinals = ::cudf::make_fixed_width_column(
              ::cudf::data_type{::cudf::type_id::INT64},
              static_cast<::cudf::size_type>(pair_view.length),
              ::cudf::mask_state::UNALLOCATED, execution_stream, scratch_resource);
          launch = cugeo_geometry_cudf_launch_fill_knn_page_ordinals(
              ordinals->mutable_view().data<std::int64_t>(), pair_view.length,
              reinterpret_cast<void*>(execution_stream.get()));
          if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
            throw StatusError(launch,
                              "launch point-region KNN page ordinals");
          }
          std::vector<::cudf::column_view> ordering_columns{
              label_table->view().column(0), ordinals->view()};
          std::vector<::cudf::order> const directions{
              ::cudf::order::ASCENDING, ::cudf::order::ASCENDING};
          std::vector<::cudf::null_order> const null_precedence{
              ::cudf::null_order::AFTER, ::cudf::null_order::AFTER};
          auto page_order = cudf_compat::sorted_order(
              ::cudf::table_view{ordering_columns}, directions, null_precedence,
              execution_stream, scratch_resource, scratch_resource);
          if (page_order == nullptr || page_order->nullable() ||
              page_order->type().id() != ::cudf::type_id::INT32 ||
              page_order->size() !=
                  static_cast<::cudf::size_type>(pair_view.length)) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                              "point-region KNN page order");
          }
          launch = cugeo_geometry_cudf_launch_ordered_postgresql_float8_average(
              page_order->view().data<std::int32_t>(),
              label_table->view().column(0).data<std::int32_t>(),
              distances.data<double>(), pair_view.length,
              static_cast<std::uint64_t>(group_state->keys->num_rows()),
              static_cast<double*>(group_state->counts.data()),
              static_cast<double*>(group_state->sums.data()),
              static_cast<double*>(group_state->sum_squares.data()),
              static_cast<std::uint32_t*>(group_state->status.data()),
              reinterpret_cast<void*>(execution_stream.get()));
          if (launch != CUGEO_GEOMETRY_CUDF_SUCCESS) {
            throw StatusError(launch,
                              "launch ordered PostgreSQL Float64 AVG");
          }
        }
        if (auto* const kept = request.exact_pairs; kept != nullptr && !kept->overflowed) {
          if (pair_view.length > kept->capacity - kept->count) {
            kept->overflowed = true;
            kept->query_rows.clear();
            kept->target_rows.clear();
            kept->distances.clear();
          } else {
            auto const rows = static_cast<::cudf::size_type>(pair_view.length);
            auto const positions = [&](std::uint64_t const* values) {
              return ::cudf::cast(
                  ::cudf::column_view{::cudf::data_type{::cudf::type_id::UINT64}, rows, values,
                                      nullptr, 0},
                  ::cudf::data_type{::cudf::type_id::INT32}, execution_stream, query_resource);
            };
            kept->query_rows.push_back(positions(pair_view.query_rows));
            kept->target_rows.push_back(positions(pair_view.target_rows));
            kept->distances.push_back(
                std::make_unique<::cudf::column>(distances, execution_stream, query_resource));
            kept->count += pair_view.length;
          }
        }
        lease.release("release point-region KNN device lease");
        reusable_lease = std::move(lease);
      }

      if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
        if (cursor_info.terminal_status != CUGEO_GEOMETRY_CUDA_SUCCESS ||
            cursor_info.completed_query_rows != domain.query_count) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "incomplete point-region KNN cursor");
        }
        cursor.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, true, diagnostic,
                         "mark point-region KNN cursor done");
        cursor_finished = true;
      }
    }
  } catch (...) {
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    if (spatial_ops.cursor_cancel(spatial_ops.state, cursor.get(),
                                  &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS) {
      cursor.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, true, diagnostic,
                       "acknowledge point-region KNN cursor cancellation");
    }
    throw;
  }

  telemetry.cursor_submissions = checked_add(
      telemetry.cursor_submissions, previous_submissions,
      "point-region KNN aggregate cursor submissions");
  auto provider = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(spatial_ops.cursor_telemetry(
                      spatial_ops.state, cursor.get(), &provider,
                      &diagnostic),
                  diagnostic, "inspect point-region KNN telemetry");
  auto const expected_cursor_next_calls = checked_add(
      cursor_pages, cursor_retries,
      "point-region KNN reconciled cursor next call count");
  if (cursor_next_calls != expected_cursor_next_calls) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-region KNN cursor call reconciliation");
  }
  validate_provider_telemetry(
      request, domain, provider, cursor_pages, previous_emitted,
      cursor_maximum_page_rows, expected_index_reuse, telemetry);
}

// Drains one certificate pass in pages of the provider's admitted page rows,
// which it sizes from its device budget (the whole query domain when it
// fits), so a pass costs one host round trip per page, not per point tile.
// consume_page(view, first_query) receives at most that many rows.
auto drain_point_region_knn_upper_cursor(
    PointRegionKnnAverageTopKRequest const& request,
    PointRegionKnnCursorDomain const& domain, std::uint32_t direction,
    std::uint32_t flags, double lower_range,
    cugeo_geometry_cuda_geometry_info const& query_info, cugeo_geometry_cuda_index_info const& index_info,
    cugeo_geometry_cuda_index* index, std::uint64_t expected_index_reuse,
    ::cuda::stream_ref execution_stream,
    PointRegionKnnLeaseQuarantine const& lease_quarantine,
    PointRegionKnnSpatialOps const& spatial_ops,
    UpperPageConsumer consume_page,
    PointRegionKnnAverageTopKTelemetry& telemetry)
    -> UpperCursorDrain
{
  auto upper_request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_request>();
  upper_request.distance_mode = request.distance_mode;
  auto const aggregate = certificate_aggregate(request);
  upper_request.aggregate = aggregate;
  upper_request.direction = direction;
  upper_request.flags = flags;
  upper_request.lower_range = lower_range;
  if (domain.first_query != 0 ||
      (domain.selection == nullptr && domain.query_count != request.query_rows) ||
      domain.query_count > request.query_rows || domain.query_count == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "KNN AVG certificate domain");
  }
  auto const domain_rows = domain.query_count;
  upper_request.first_query = 0;
  upper_request.query_count = domain_rows;
  upper_request.k = request.k;
  upper_request.expected_query_identity = query_info.identity;
  upper_request.expected_region_identity = index_info.region_identity;

  UpperCursorOwner cursor{upper_cursor_owner_ops(spatial_ops)};
  auto spatial_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  cursor.acquire(
      [&](cugeo_geometry_cuda_point_region_knn_bound_cursor** value,
          cugeo_geometry_cuda_diagnostic* acquire_diagnostic) noexcept {
        return spatial_ops.upper_cursor_create(
            spatial_ops.state, request.spatial_context,
            request.query_points, index, &upper_request, domain.selection,
            value, &spatial_stats, acquire_diagnostic);
      },
      "create point-region KNN AVG upper-certificate cursor");
  observe_stats(telemetry, spatial_stats);

  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto initial = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
  require_spatial(spatial_ops.upper_cursor_info(
                      spatial_ops.state, cursor.get(), &initial, &diagnostic),
                  diagnostic, "inspect initial KNN AVG upper cursor");
  if (initial.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE ||
      initial.terminal_status != CUGEO_GEOMETRY_CUDA_SUCCESS || initial.batches != 0 ||
      initial.completed_query_rows != 0 || initial.emitted_rows != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "malformed initial KNN AVG upper cursor");
  }

  auto admitted = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>();
  require_spatial(spatial_ops.upper_cursor_telemetry(
                      spatial_ops.state, cursor.get(), &admitted, &diagnostic),
                  diagnostic, "inspect admitted KNN AVG upper page rows");
  if (admitted.admitted_page_rows == 0 ||
      admitted.admitted_page_rows > domain_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "malformed admitted KNN AVG upper page rows");
  }
  auto const page_capacity = admitted.admitted_page_rows;
  auto capacity = page_capacity;
  std::uint64_t completed{};
  std::uint64_t pages{};
  std::uint64_t maximum_page{};
  auto submitted_launches = initial.submitted_launches;
  LeaseOwner reusable_lease{lease_owner_ops(spatial_ops),
                            lease_owner_quarantine(lease_quarantine)};
  try {
    while (true) {
      cugeo_geometry_cuda_result* page_value{};
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      spatial_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
      auto const status = spatial_ops.upper_cursor_next(
          spatial_ops.state, cursor.get(), capacity, &page_value,
          &spatial_stats, &diagnostic);
      ResultOwner page{result_owner_ops(spatial_ops), page_value};
      if (status == CUGEO_GEOMETRY_CUDA_CAPACITY && page.get() == nullptr) {
        auto retry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
        auto retry_diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        require_spatial(spatial_ops.upper_cursor_info(
                            spatial_ops.state, cursor.get(), &retry,
                            &retry_diagnostic),
                        retry_diagnostic,
                        "inspect retryable KNN AVG upper capacity");
        if (retry.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE ||
            retry.terminal_status != CUGEO_GEOMETRY_CUDA_SUCCESS ||
            retry.batches != pages ||
            retry.completed_query_rows != completed ||
            retry.emitted_rows != completed ||
            retry.submitted_launches != submitted_launches) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "malformed retryable KNN AVG upper capacity");
        }
        if (capacity == 1) {
          require_spatial(status, diagnostic,
                          "terminal KNN AVG upper capacity failure");
        }
        capacity = std::max<std::uint64_t>(1, capacity / 2);
        continue;
      }
      require_spatial(status, diagnostic, "advance KNN AVG upper cursor");
      if (page.get() == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "missing KNN AVG upper page");
      }
      observe_stats(telemetry, spatial_stats);

      auto page_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      require_spatial(spatial_ops.result_info(
                          spatial_ops.state, page.get(), &page_info,
                          &diagnostic),
                      diagnostic, "inspect KNN AVG upper page");
      if (page_info.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND ||
          page_info.provider != request.provider ||
          page_info.length == 0 || page_info.length > capacity ||
          page_info.capacity < page_info.length ||
          page_info.length > domain_rows - completed) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "malformed KNN AVG upper page");
      }

      auto view = cugeo::geometry::cuda::descriptor<
          cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view>();
      LeaseOwner lease{std::move(reusable_lease)};
      lease.acquire(
          [&](cugeo_geometry_cuda_device_lease** value,
              cugeo_geometry_cuda_diagnostic* acquire_diagnostic) noexcept {
            return spatial_ops.borrow_upper(
                spatial_ops.state, page.get(),
                reinterpret_cast<CUstream>(execution_stream.get()), &view,
                value, acquire_diagnostic);
          },
          "borrow KNN AVG upper page device view");
      if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND ||
          view.provider != request.provider ||
          view.length != page_info.length ||
          view.capacity < view.length || view.cuda_context != request.cuda_context ||
          view.device_ordinal != request.device_ordinal ||
          view.query_rows == nullptr || view.bounds == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "malformed KNN AVG upper device view");
      }
      consume_page(view, completed);
      lease.release("release KNN AVG upper device lease");
      reusable_lease = std::move(lease);

      completed = checked_add(completed, page_info.length,
                              "KNN AVG upper completed rows");
      pages = checked_add(pages, 1, "KNN AVG upper page count");
      maximum_page = std::max(maximum_page, page_info.length);

      auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      require_spatial(spatial_ops.upper_cursor_info(
                          spatial_ops.state, cursor.get(), &info,
                          &diagnostic),
                      diagnostic, "inspect KNN AVG upper cursor");
      if ((info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
           info.state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) ||
          info.terminal_status != CUGEO_GEOMETRY_CUDA_SUCCESS ||
          info.batches != pages || info.completed_query_rows != completed ||
          info.emitted_rows != completed ||
          info.submitted_launches < submitted_launches) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "malformed KNN AVG upper cursor progress");
      }
      submitted_launches = info.submitted_launches;
      if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
        if (completed != domain_rows) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "incomplete KNN AVG upper cursor");
        }
        cursor.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, true, diagnostic,
                         "mark KNN AVG upper cursor done");
        break;
      }
    }
  } catch (...) {
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    if (spatial_ops.upper_cursor_cancel(spatial_ops.state, cursor.get(),
                                        &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS) {
      cursor.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, true, diagnostic,
                       "acknowledge KNN AVG upper cursor cancellation");
    }
    throw;
  }

  auto provider =
      cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(spatial_ops.upper_cursor_telemetry(
                      spatial_ops.state, cursor.get(), &provider,
                      &diagnostic),
                  diagnostic, "inspect KNN AVG upper telemetry");
  if (provider.provider != request.provider ||
      provider.distance_mode != request.distance_mode ||
      provider.aggregate != aggregate ||
      provider.direction != direction ||
      provider.first_query != 0 || provider.query_count != domain_rows ||
      provider.k != request.k || provider.index_preparation_count != 1 ||
      provider.index_reuse_count != expected_index_reuse ||
      provider.completed_query_rows != domain_rows ||
      provider.finite_certificates + provider.fallback_certificates !=
          domain_rows ||
      provider.maximum_emitted_page_rows != maximum_page ||
      provider.effective_page_capacity > page_capacity ||
      provider.requested_page_capacity > page_capacity ||
      provider.certificate_pages != pages) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "KNN AVG upper provider telemetry mismatch");
  }
  telemetry.index_reuse_count = expected_index_reuse;
  return {provider, pages};
}

}
