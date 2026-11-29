// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_point_region_knn_average_top_k_fake.hpp"

namespace knn_average_top_k_test {

cugeo_geometry_cudf_status retain_context(void* opaque) noexcept
{
  ++static_cast<LifetimeState*>(opaque)->context_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release_context(void* opaque) noexcept
{
  auto& state = *static_cast<LifetimeState*>(opaque);
  if (state.context_references != 1) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  --state.context_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status retain_resource(void* opaque) noexcept
{
  ++static_cast<LifetimeState*>(opaque)->resource_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release_resource(void* opaque) noexcept
{
  auto& state = *static_cast<LifetimeState*>(opaque);
  if (state.context_depth != 1 || state.resource_references != 1) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  --state.resource_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status enter_primary(void* opaque) noexcept
{
  auto& state = *static_cast<LifetimeState*>(opaque);
  if (state.context_depth != 0 ||
      cuCtxPushCurrent(state.context) != CUDA_SUCCESS) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  state.context_depth = 1;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status leave_primary(void* opaque) noexcept
{
  auto& state = *static_cast<LifetimeState*>(opaque);
  if (state.context_depth != 1) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  CUcontext popped{};
  if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != state.context) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  state.context_depth = 0;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void gather_quarantine(void* opaque,
                       CheckedGatherQuarantine* closure) noexcept
{
  auto& state = *static_cast<LifetimeState*>(opaque);
  assert(state.quarantined == nullptr);
  state.quarantined = closure;
}

CheckedGatherLifetimeOps lifetime_ops(LifetimeState& state)
{
  return {retain_context, release_context, retain_resource, release_resource,
          enter_primary, leave_primary, gather_quarantine, &state, &state,
          &state};
}

void expect_lifetime_retired(LifetimeState const& state)
{
  assert(state.context_references == 0);
  assert(state.resource_references == 0);
  assert(state.context_depth == 0);
  assert(state.quarantined == nullptr);
}

cugeo_geometry_cuda_geometry_identity point_identity()
{
  cugeo_geometry_cuda_geometry_identity value{};
  value.hi = 0;
  value.lo = 0x2222;
  value.assurance_hi = value.hi;
  value.assurance_lo = value.lo;
  value.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  return value;
}

cugeo_geometry_cuda_geometry_identity region_identity()
{
  cugeo_geometry_cuda_geometry_identity value{};
  value.hi = 0;
  value.lo = 0x4444;
  value.assurance_hi = value.hi;
  value.assurance_lo = value.lo;
  value.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  return value;
}

cugeo_geometry_cuda_geometry* fake_query_points()
{
  return reinterpret_cast<cugeo_geometry_cuda_geometry*>(0x2000);
}

cugeo_geometry_cuda_geometry* fake_target_regions()
{
  return reinterpret_cast<cugeo_geometry_cuda_geometry*>(0x3000);
}

cugeo_geometry_cuda_status fake_geometry_info(void* opaque, cugeo_geometry_cuda_context*,
                                cugeo_geometry_cuda_geometry* geometry,
                                cugeo_geometry_cuda_geometry_info* output,
                                cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  ++state.geometry_info_calls;
  output->provider = state.provider;
  if (geometry == fake_target_regions()) {
    output->kind = CUGEO_GEOMETRY_CUDA_REGION;
    output->rows = state.target_rows;
    output->identity = region_identity();
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
  }
  output->kind = CUGEO_GEOMETRY_CUDA_POINT;
  output->rows = state.query_rows;
  output->identity = point_identity();
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_index_info(void* opaque, cugeo_geometry_cuda_index* index,
                             cugeo_geometry_cuda_index_info* output,
                             cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  if (index != fake_index(state)) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
  output->provider = state.provider;
  output->rows = state.target_rows;
  output->groups = state.target_rows;
  output->region_identity = region_identity();
  output->key_version_hi = region_identity().hi;
  output->key_version_lo = region_identity().lo;
  output->preparation_count = 1;
  output->reuse_count = state.index_reuses;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

void start_fake_cursor(FakeSpatial& state,
                       cugeo_geometry_cuda_point_region_nearest_request const& request,
                       bool selected) noexcept
{
  state.next_page = 0;
  state.batches = 0;
  state.emitted = 0;
  state.submissions = state.initial_submissions;
  state.requested_capacity = 0;
  state.effective_capacity = 0;
  state.maximum_page = 0;
  state.capacity_rejected = false;
  state.cancelled = false;
  state.cursor_released = false;
  state.selected_cursor = selected;
  state.active_first_query = request.first_query;
  state.active_query_rows = request.query_count;
  ++state.cursor_creations;
  ++state.index_reuses;
}

cugeo_geometry_cuda_status fake_cursor_create(
    void* opaque, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_index* index,
    cugeo_geometry_cuda_point_region_nearest_request const* request,
    cugeo_geometry_cuda_point_region_nearest_cursor** output, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  if (index != fake_index(state) || request == nullptr || output == nullptr ||
      request->distance_mode != state.distance_mode ||
      request->first_query != 0 || request->query_count != state.query_rows ||
      request->k != state.k ||
      request->expected_query_identity.hi != point_identity().hi ||
      request->expected_query_identity.lo != point_identity().lo ||
      request->expected_region_identity.hi != region_identity().hi ||
      request->expected_region_identity.lo != region_identity().lo) {
    return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
  }
  start_fake_cursor(state, *request, false);
  *output = reinterpret_cast<cugeo_geometry_cuda_point_region_nearest_cursor*>(&state);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_cursor_create_selected_device(
    void* opaque, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_index* index,
    cugeo_geometry_cuda_point_region_nearest_request const* request,
    cugeo_geometry_cuda_cuda_row_selection_desc const* selection,
    cugeo_geometry_cuda_point_region_nearest_cursor** output, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  if (output != nullptr) *output = nullptr;
  if (index != fake_index(state) || request == nullptr ||
      selection == nullptr || output == nullptr ||
      request->distance_mode != state.distance_mode ||
      request->first_query != 0 ||
      request->query_count != selection->count || request->k != state.k ||
      request->expected_query_identity.hi != point_identity().hi ||
      request->expected_query_identity.lo != point_identity().lo ||
      request->expected_region_identity.hi != region_identity().hi ||
      request->expected_region_identity.lo != region_identity().lo) {
    return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
  }
  std::vector<std::uint64_t> rows(
      static_cast<std::size_t>(selection->count));
  // Like CugeoGeometryCuda, order the copy after the producer stream's writes.
  if (!rows.empty() &&
      (cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(
           selection->producer_stream)) != cudaSuccess ||
       cudaMemcpy(rows.data(), selection->rows, selection->rows_bytes,
                  cudaMemcpyDeviceToHost) != cudaSuccess)) {
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  for (std::size_t row = 0; row < rows.size(); ++row) {
    if (rows[row] >= state.query_rows ||
        (row != 0 && rows[row - 1] >= rows[row])) {
      return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    }
  }
  if (state.next_selected_run >= state.selected_runs.size() ||
      state.selected_runs[state.next_selected_run].rows != rows) {
    return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
  }
  state.active_selected_run = state.next_selected_run++;
  start_fake_cursor(state, *request, true);
  ++state.selected_cursor_creations;
  *output = reinterpret_cast<cugeo_geometry_cuda_point_region_nearest_cursor*>(&state);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

void fake_cursor_release(void* opaque,
                         cugeo_geometry_cuda_point_region_nearest_cursor*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  state.cursor_released = true;
  ++state.cursor_releases;
}

cugeo_geometry_cuda_status fake_cursor_next(void* opaque,
                              cugeo_geometry_cuda_point_region_nearest_cursor*,
                              std::uint64_t capacity, cugeo_geometry_cuda_result** output,
                              cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  state.requested_capacity = std::max(state.requested_capacity, capacity);
  if (state.reject_initial_capacity && !state.capacity_rejected &&
      capacity > state.capacity_gate) {
    state.capacity_rejected = true;
    *output = nullptr;
    return CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  auto const& active_pages = state.current_pages();
  if (state.next_page >= active_pages.size()) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  auto const& page = active_pages[state.next_page];
  if (page.length > capacity) {
    *output = nullptr;
    return CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  state.current_page = state.next_page++;
  ++state.batches;
  if (state.advance_submissions) ++state.submissions;
  state.emitted += page.length;
  state.effective_capacity = std::max(state.effective_capacity, capacity);
  state.maximum_page = std::max(state.maximum_page, page.length);
  state.active_result_upper = false;
  *output = reinterpret_cast<cugeo_geometry_cuda_result*>(&state);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_cursor_cancel(void* opaque,
                                cugeo_geometry_cuda_point_region_nearest_cursor*,
                                cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  state.cancelled = true;
  ++state.cursor_cancellations;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_cursor_info(
    void* opaque, cugeo_geometry_cuda_point_region_nearest_cursor*,
    cugeo_geometry_cuda_point_region_nearest_cursor_info* output,
    cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  auto const& active_pages = state.current_pages();
  auto const done = ((state.initially_done || active_pages.empty()) &&
                     state.next_page == 0) ||
                    (state.next_page != 0 &&
                     active_pages[state.next_page - 1].done);
  output->state = done ? CUGEO_GEOMETRY_CUDA_CURSOR_DONE : CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
  output->terminal_status = CUGEO_GEOMETRY_CUDA_SUCCESS;
  output->batches = state.batches +
                    (state.batches != 0 && state.report_extra_cursor_batch
                         ? 1
                         : 0);
  output->completed_query_rows = state.completed();
  output->emitted_rows = state.emitted;
  output->submitted_launches = state.submissions;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_cursor_telemetry(
    void* opaque, cugeo_geometry_cuda_point_region_nearest_cursor*,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* output,
    cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  output->provider = state.provider;
  output->distance_mode = state.distance_mode;
  output->first_query = state.active_first_query;
  output->query_count = state.active_query_rows;
  output->k = state.k;
  output->index_preparation_count = 1;
  output->retained_index_bytes = 1024;
  output->index_reuse_count = state.index_reuses;
  output->requested_pair_capacity = state.effective_capacity;
  output->effective_pair_capacity = state.effective_capacity;
  output->maximum_emitted_page_rows = state.maximum_page;
  output->admitted_query_tile_rows =
      std::min<std::uint64_t>(state.active_query_rows, 3);
  output->completed_query_rows = state.completed();
  output->query_tiles = state.completed() == 0 ? 0 : 1;
  output->radius_rounds = state.batches == 0 ? 0 : state.completed() + 7;
  output->exhaustive_rounds =
      state.target_rows == 0 ? state.completed() : 0;
  output->tree_node_visits = state.emitted * 4;
  output->bbox_candidate_pairs = state.emitted * 3;
  output->refinement_pairs = state.report_refinement_above_bbox
                                 ? output->bbox_candidate_pairs + 1
                                 : state.emitted * 2;
  output->finite_distance_pairs = state.emitted;
  output->emitted_pairs = state.emitted;
  output->cursor_launches =
      state.batches == 0 ? 0 : state.submissions * 3 + 1;
  output->logical_workspace_peak_bytes = state.batches == 0 ? 0 : 4096;
  output->physical_workspace_peak_bytes = state.batches == 0 ? 0 : 2048;
  if (state.telemetry_reports < state.reported_index_reuses.size()) {
    state.reported_index_reuses[state.telemetry_reports] =
        output->index_reuse_count;
    state.reported_maximum_pages[state.telemetry_reports] =
        output->maximum_emitted_page_rows;
  }
  ++state.telemetry_reports;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_upper_cursor_create(
    void* opaque, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_index*,
    cugeo_geometry_cuda_point_region_knn_bound_request const* request,
    cugeo_geometry_cuda_cuda_row_selection_desc const* selection,
    cugeo_geometry_cuda_point_region_knn_bound_cursor** output, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  if (output != nullptr) *output = nullptr;
  // The scripted certificate pages cover the contiguous domain only.
  if (selection != nullptr) return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
  if (state.upper_create_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    if (diagnostic != nullptr) diagnostic->status = state.upper_create_status;
    return state.upper_create_status;
  }
  if (request == nullptr || output == nullptr ||
      request->distance_mode != state.distance_mode ||
      request->aggregate != state.upper_aggregate ||
      request->direction != CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER ||
      request->first_query != 0 || request->query_count != state.query_rows ||
      request->k != state.k || state.upper_bounds.size() == 0 ||
      request->expected_query_identity.lo != point_identity().lo ||
      request->expected_region_identity.lo != region_identity().lo) {
    return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
  }
  state.upper_next_page = 0;
  state.upper_current_page = 0;
  state.upper_batches = 0;
  state.upper_completed = 0;
  state.upper_requested_capacity = 0;
  state.upper_effective_capacity = 0;
  state.upper_maximum_page = 0;
  state.upper_capacity_rejected = false;
  ++state.upper_cursor_creations;
  ++state.index_reuses;
  *output = reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(&state);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

void fake_upper_cursor_release(
    void* opaque, cugeo_geometry_cuda_point_region_knn_bound_cursor*) noexcept
{
  ++static_cast<FakeSpatial*>(opaque)->upper_cursor_releases;
}

cugeo_geometry_cuda_status fake_upper_cursor_next(
    void* opaque, cugeo_geometry_cuda_point_region_knn_bound_cursor*,
    std::uint64_t capacity, cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  if (output != nullptr) *output = nullptr;
  if (state.upper_next_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    if (diagnostic != nullptr) diagnostic->status = state.upper_next_status;
    return state.upper_next_status;
  }
  state.upper_requested_capacity =
      std::max(state.upper_requested_capacity, capacity);
  if (state.upper_reject_initial_capacity &&
      !state.upper_capacity_rejected && capacity > state.upper_capacity_gate) {
    state.upper_capacity_rejected = true;
    return CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  if (state.upper_next_page >= state.upper_pages.size()) {
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  auto const& page = state.upper_pages[state.upper_next_page];
  if (page.length == 0 || page.length > capacity) return CUGEO_GEOMETRY_CUDA_CAPACITY;
  state.upper_current_page = state.upper_next_page++;
  ++state.upper_batches;
  state.upper_completed += page.length;
  state.upper_effective_capacity =
      std::max(state.upper_effective_capacity, capacity);
  state.upper_maximum_page = std::max(state.upper_maximum_page, page.length);
  state.active_result_upper = true;
  *output = reinterpret_cast<cugeo_geometry_cuda_result*>(&state);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_upper_cursor_cancel(
    void* opaque, cugeo_geometry_cuda_point_region_knn_bound_cursor*,
    cugeo_geometry_cuda_diagnostic*) noexcept
{
  ++static_cast<FakeSpatial*>(opaque)->upper_cursor_cancellations;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_upper_cursor_info(
    void* opaque, cugeo_geometry_cuda_point_region_knn_bound_cursor*,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_info* output,
    cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  auto const done = state.upper_next_page != 0 &&
      state.upper_pages[state.upper_next_page - 1].done;
  output->state = done ? CUGEO_GEOMETRY_CUDA_CURSOR_DONE : CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
  output->terminal_status = CUGEO_GEOMETRY_CUDA_SUCCESS;
  output->batches = state.upper_batches +
      (state.upper_mutate_capacity_progress &&
               state.upper_capacity_rejected && state.upper_next_page == 0
           ? 1
           : 0);
  output->completed_query_rows = state.upper_completed;
  output->emitted_rows = state.upper_completed;
  output->submitted_launches =
      state.upper_initial_submissions + state.upper_batches;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_upper_cursor_telemetry(
    void* opaque, cugeo_geometry_cuda_point_region_knn_bound_cursor*,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry* output,
    cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  output->provider = state.provider;
  output->distance_mode = state.distance_mode;
  output->aggregate = state.upper_aggregate;
  output->direction = CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER;
  output->first_query = 0;
  output->query_count = state.query_rows;
  output->k = state.k;
  output->index_preparation_count = 1;
  output->retained_index_bytes = 1024;
  output->index_reuse_count = state.index_reuses;
  output->grid_cells = 256;
  output->retained_seed_rows = 256 * state.k;
  // Like CugeoGeometryCuda with ample memory, one page admits the query domain.
  output->admitted_page_rows = state.query_rows;
  output->requested_page_capacity = state.upper_effective_capacity;
  output->effective_page_capacity = state.upper_effective_capacity;
  output->maximum_emitted_page_rows = state.upper_maximum_page;
  output->completed_query_rows = state.upper_completed;
  output->finite_certificates = state.upper_finite_count;
  output->fallback_certificates = state.query_rows - state.upper_finite_count;
  output->seed_score_passes = 256;
  output->topk_selections = 256;
  output->certificate_pages = state.upper_batches;
  output->reduction_passes = state.upper_batches;
  output->logical_workspace_peak_bytes = 2048;
  output->physical_workspace_peak_bytes = 1024;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

void fake_result_release(void* opaque, cugeo_geometry_cuda_result*) noexcept
{
  ++static_cast<FakeSpatial*>(opaque)->results_released;
}

cugeo_geometry_cuda_status fake_result_info(void* opaque, cugeo_geometry_cuda_result*,
                              cugeo_geometry_cuda_result_info* output,
                              cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  if (state.active_result_upper) {
    auto const& page = state.upper_pages[state.upper_current_page];
    output->kind = CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND;
    output->provider = state.provider;
    output->capacity = state.upper_effective_capacity;
    output->length = page.length;
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
  }
  auto const& page = state.current_pages()[state.current_page];
  output->kind = CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS;
  output->provider = state.provider;
  output->capacity = state.effective_capacity;
  output->length = page.length;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_borrow_upper(
    void* opaque, cugeo_geometry_cuda_result*, CUstream,
    cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view* output,
    cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  if (state.upper_borrow_status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    if (diagnostic != nullptr) diagnostic->status = state.upper_borrow_status;
    return state.upper_borrow_status;
  }
  auto const& page = state.upper_pages[state.upper_current_page];
  output->kind = CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND;
  output->provider = state.provider;
  output->capacity = state.upper_effective_capacity;
  output->length = page.length;
  output->query_rows =
      static_cast<std::uint64_t const*>(state.upper_query_ids.data()) +
      page.offset;
  output->bounds =
      static_cast<double const*>(state.upper_bounds.data()) + page.offset;
  output->cuda_context = state.context;
  output->device_ordinal = 0;
  *lease = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&state);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_borrow_pairs(
    void* opaque, cugeo_geometry_cuda_result*, CUstream,
    cugeo_geometry_cuda_cuda_point_region_nearest_result_view* output,
    cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic*) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  auto const& page = state.current_pages()[state.current_page];
  output->kind = CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS;
  output->provider = state.provider;
  output->capacity = state.effective_capacity;
  output->length = page.length;
  output->query_rows =
      static_cast<std::uint64_t const*>(state.query_ids.data()) + page.offset;
  output->target_rows =
      static_cast<std::uint64_t const*>(state.target_ids.data()) + page.offset;
  output->distances =
      static_cast<double const*>(state.distances.data()) + page.offset;
  output->cuda_context = state.context;
  output->device_ordinal = 0;
  *lease = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&state);
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

cugeo_geometry_cuda_status fake_lease_release(void* opaque, cugeo_geometry_cuda_device_lease*,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  ++state.leases_released;
  if (state.fail_lease_release_once ||
      state.leases_released == state.fail_lease_release_call) {
    state.fail_lease_release_once = false;
    state.fail_lease_release_call = 0;
    if (diagnostic != nullptr) {
      diagnostic->status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
      std::strncpy(diagnostic->message,
                   "injected point-region KNN lease release failure",
                   sizeof(diagnostic->message) - 1);
    }
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

PointRegionKnnSpatialOps fake_ops(FakeSpatial& state)
{
  auto const upper = state.upper_bounds.size() != 0;
  return {fake_geometry_info, fake_index_info, fake_cursor_create,
          fake_cursor_create_selected_device, fake_cursor_release,
          fake_cursor_next, fake_cursor_cancel, fake_cursor_info,
          fake_cursor_telemetry,
          upper ? fake_upper_cursor_create : nullptr,
          upper ? fake_upper_cursor_release : nullptr,
          upper ? fake_upper_cursor_next : nullptr,
          upper ? fake_upper_cursor_cancel : nullptr,
          upper ? fake_upper_cursor_info : nullptr,
          upper ? fake_upper_cursor_telemetry : nullptr,
          fake_result_release, fake_result_info, fake_borrow_pairs,
          upper ? fake_borrow_upper : nullptr, fake_lease_release, &state};
}

void lease_quarantine(void* opaque, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept
{
  auto& state = *static_cast<FakeSpatial*>(opaque);
  ++state.quarantined_leases;
  assert(state.quarantined_lease == nullptr);
  state.quarantined_lease = ticket->value;
  state.retained_lease = std::move(ticket);
}

std::unique_ptr<::cudf::column> nullable_int64(
    std::vector<std::int64_t> const& values,
    std::vector<std::size_t> const& null_rows, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto result = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::INT64},
      static_cast<::cudf::size_type>(values.size()),
      null_rows.empty() ? ::cudf::mask_state::UNALLOCATED
                        : ::cudf::mask_state::ALL_VALID,
      stream, resource);
  if (!values.empty()) {
    runtime(cudaMemcpyAsync(result->mutable_view().data<std::int64_t>(),
                            values.data(), values.size() * sizeof(values[0]),
                            cudaMemcpyHostToDevice, stream.get()));
  }
  if (!null_rows.empty()) {
    auto constexpr bits = sizeof(::cudf::bitmask_type) * 8;
    std::vector<::cudf::bitmask_type> mask(
        (values.size() + bits - 1) / bits,
        std::numeric_limits<::cudf::bitmask_type>::max());
    for (auto const row : null_rows) {
      mask[row / bits] &=
          ~(::cudf::bitmask_type{1}
            << static_cast<unsigned>(row % bits));
    }
    runtime(cudaMemcpyAsync(result->mutable_view().null_mask(), mask.data(),
                            mask.size() * sizeof(mask[0]),
                            cudaMemcpyHostToDevice, stream.get()));
    result->set_null_count(static_cast<::cudf::size_type>(null_rows.size()));
  }
  runtime(cudaStreamSynchronize(stream.get()));
  return result;
}

std::unique_ptr<::cudf::column> float64_column(
    std::vector<double> const& values, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto result = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::FLOAT64},
      static_cast<::cudf::size_type>(values.size()),
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  runtime(cudaMemcpyAsync(result->mutable_view().data<double>(),
                          values.data(), values.size() * sizeof(values[0]),
                          cudaMemcpyHostToDevice, stream.get()));
  return result;
}

std::unique_ptr<::cudf::column> strings_column(
    std::vector<std::string> const& values, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (auto const& value : values) {
    chars += value;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto offsets_column = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(offsets.size()),
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  runtime(cudaMemcpyAsync(offsets_column->mutable_view().data<std::int32_t>(),
                          offsets.data(), offsets.size() * sizeof(offsets[0]),
                          cudaMemcpyHostToDevice, stream.get()));
  rmm::device_buffer bytes{chars.size(), stream, resource};
  if (!chars.empty()) {
    runtime(cudaMemcpyAsync(bytes.data(), chars.data(), chars.size(),
                            cudaMemcpyHostToDevice, stream.get()));
  }
  runtime(cudaStreamSynchronize(stream.get()));
  return ::cudf::make_strings_column(
      static_cast<::cudf::size_type>(values.size()), std::move(offsets_column),
      std::move(bytes), 0, rmm::device_buffer{});
}

PointRegionKnnCursorDrainPlan single_drain_plan(
    cugeo_geometry_cuda_cuda_row_selection_desc const* selection)
{
  assert(selection != nullptr);
  PointRegionKnnCursorDrainPlan plan;
  plan.domains[0] = {0, selection->count, selection};
  plan.domain_count = 1;
  return plan;
}

PointRegionKnnCursorDrainPlan two_drain_plan(
    cugeo_geometry_cuda_cuda_row_selection_desc const* first,
    cugeo_geometry_cuda_cuda_row_selection_desc const* second)
{
  assert(first != nullptr && second != nullptr);
  PointRegionKnnCursorDrainPlan plan;
  plan.domains[0] = {0, first->count, first};
  plan.domains[1] = {0, second->count, second};
  plan.domain_count = 2;
  plan.assurance =
      PointRegionKnnCursorDrainAssurance::selected_domains_disjoint;
  return plan;
}

std::vector<std::int64_t> copy_int64(::cudf::column_view const& column,
                                     ::cuda::stream_ref stream)
{
  std::vector<std::int64_t> output(static_cast<std::size_t>(column.size()));
  if (!output.empty()) {
    runtime(cudaMemcpyAsync(output.data(), column.data<std::int64_t>(),
                            output.size() * sizeof(output[0]),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  return output;
}

std::vector<double> copy_double(::cudf::column_view const& column,
                                ::cuda::stream_ref stream)
{
  std::vector<double> output(static_cast<std::size_t>(column.size()));
  if (!output.empty()) {
    runtime(cudaMemcpyAsync(output.data(), column.data<double>(),
                            output.size() * sizeof(output[0]),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  return output;
}

std::vector<::cudf::bitmask_type> copy_mask(::cudf::column_view const& column,
                                         ::cuda::stream_ref stream)
{
  auto constexpr bits = sizeof(::cudf::bitmask_type) * 8;
  std::vector<::cudf::bitmask_type> output(
      (static_cast<std::size_t>(column.size()) + bits - 1) / bits);
  if (!output.empty()) {
    runtime(cudaMemcpyAsync(output.data(), column.null_mask(),
                            output.size() * sizeof(output[0]),
                            cudaMemcpyDeviceToHost, stream.get()));
  }
  return output;
}

bool valid(std::vector<::cudf::bitmask_type> const& mask, std::size_t row)
{
  auto constexpr bits = sizeof(::cudf::bitmask_type) * 8;
  return (mask[row / bits] &
          (::cudf::bitmask_type{1} << static_cast<unsigned>(row % bits))) != 0;
}

bool g_ordered_average = true;

PointRegionKnnAverageTopKRequest request_for(
    FakeSpatial& state, ::cudf::table_view const& keys, std::uint64_t limit)
{
  PointRegionKnnAverageTopKRequest request{
          reinterpret_cast<cugeo_geometry_cuda_context*>(0x1000),
          fake_query_points(),
          fake_target_regions(),
          &keys,
          static_cast<std::uint32_t>(keys.num_columns()),
          state.query_rows,
          state.target_rows,
          state.distance_mode,
          state.k,
          8,
          limit,
          {0x5000 + state.query_rows, 0x6000 + state.query_rows},
          state.target_domain,
          state.context,
          0,
          state.provider};
  request.target_index = fake_index(state);
  request.ordered_average = g_ordered_average;
  return request;
}

}
