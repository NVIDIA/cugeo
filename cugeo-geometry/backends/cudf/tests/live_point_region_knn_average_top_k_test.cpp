// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_point_region_knn_average_top_k_fake.hpp"

namespace knn_average_top_k_test {

void canonical_hostile_and_second_caller(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  assert(point_identity().hi == 0 && point_identity().lo != 0);
  assert(region_identity().hi == 0 && region_identity().lo != 0);
  std::vector<std::uint64_t> queries{
      0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 5, 5, 5, 6, 6, 6, 7, 7, 7};
  std::vector<std::uint64_t> targets(queries.size());
  for (std::size_t row = 0; row < targets.size(); ++row) {
    targets[row] = row % 3;
  }
  std::vector<double> distances{1,   2,   3,   10,  20,  30, 4,
                                5,   6,   7,   8,   9,   2,  2,
                                2,   100, 100, 100, 50,  50, 50};
  std::vector<Page> pages{{0, 0, 0, false}, {0, 4, 2, false},
                          {4, 4, 3, false}, {8, 4, 4, false},
                          {12, 4, 6, false}, {16, 4, 7, false},
                          {20, 1, 8, true}};
  FakeSpatial state{context, stream, resource, 8, 5, 3,
                    queries, targets, distances, pages};
  state.initial_submissions = 5;
  auto key = nullable_int64({10, 20, 0, 10, 30, 40, 50, 60}, {2},
                            stream, resource);
  ::cudf::table_view keys{{key->view()}};
  LifetimeState lifetime{context};
  auto bounded_request = request_for(state, keys, 5);
  auto const checked =
      preflight_point_region_knn_average_top_k(bounded_request);
  assert(checked.query_rows == 8 && checked.target_rows == 5);

  auto row_limit_request = bounded_request;
  row_limit_request.target_rows =
      std::numeric_limits<std::uint64_t>::max();
  LifetimeState row_limit_lifetime{context};
  DenialState row_limit_denied;
  {
    CurrentResourceDenial denial{row_limit_denied};
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] {
      (void)execute_point_region_knn_average_top_k(
          row_limit_request, stream, resource,
          lifetime_ops(row_limit_lifetime),
          {lease_quarantine, &state}, fake_ops(state),
          real_native_relational_ops());
    });
  }
  assert(row_limit_denied.allocations == 0);
  expect_lifetime_retired(row_limit_lifetime);
  assert(state.geometry_info_calls == 0);

  auto mixed_invalid_request = row_limit_request;
  mixed_invalid_request.spatial_context = nullptr;
  expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] {
    (void)preflight_point_region_knn_average_top_k(mixed_invalid_request);
  });

  auto invalid_domain_request = bounded_request;
  invalid_domain_request.query_domain = {};
  expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] {
    (void)preflight_point_region_knn_average_top_k(invalid_domain_request);
  });
  assert(state.geometry_info_calls == 0);

  DenialState denied;
  {
    CurrentResourceDenial denial{denied};
    auto result = execute_point_region_knn_average_top_k(
        bounded_request, stream, resource,
        lifetime_ops(lifetime), {lease_quarantine, &state}, fake_ops(state),
        real_native_relational_ops());
    auto const view = result.view();
    assert(view.num_columns() == 2 && view.num_rows() == 5);
    auto actual_keys = copy_int64(view.column(0), stream);
    auto actual_averages = copy_double(view.column(1), stream);
    auto actual_mask = copy_mask(view.column(0), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    std::array<std::int64_t, 5> const expected_keys{50, 60, 20, 10, 0};
    std::array<double, 5> const expected_averages{100, 50, 20, 5, 5};
    for (std::size_t row = 0; row < expected_keys.size(); ++row) {
      assert(actual_averages[row] == expected_averages[row]);
      assert(valid(actual_mask, row) == (row != 4));
      if (row != 4) assert(actual_keys[row] == expected_keys[row]);
    }
    auto const& telemetry = result.telemetry();
    assert(telemetry.cursor_next_calls == pages.size() + 1);
    assert(telemetry.pages == pages.size());
    assert(telemetry.capacity_retries == 1);
    assert(telemetry.empty_active_pages == 1);
    assert(telemetry.empty_terminal_pages == 0);
    assert(telemetry.nonempty_pages == pages.size() - 1);
    assert(telemetry.checked_gather_calls == telemetry.nonempty_pages);
    assert(telemetry.checked_gather_rows == queries.size());
    assert(telemetry.emitted_rows == queries.size());
    assert(telemetry.neighbor_occurrences == queries.size());
    assert(telemetry.grouped_rows == 6);
    assert(telemetry.final_rows == 5);
    assert(telemetry.final_page_capacity == 4);
    assert(telemetry.provider.admitted_query_tile_rows == 3);
    assert(telemetry.provider.query_tiles == 1);
    assert(telemetry.provider.completed_query_rows == state.query_rows);
    assert(telemetry.provider.radius_rounds == state.query_rows + 7);
    assert(telemetry.provider.exhaustive_rounds == 0);
    assert(telemetry.provider.tree_node_visits == queries.size() * 4);
    assert(telemetry.provider.bbox_candidate_pairs == queries.size() * 3);
    assert(telemetry.provider.refinement_pairs == queries.size() * 2);
    assert(telemetry.provider.finite_distance_pairs == queries.size());
    assert(telemetry.provider.retained_index_bytes == 1024);
    assert(telemetry.provider.requested_pair_capacity == 4);
    assert(telemetry.provider.effective_pair_capacity == 4);
    assert(telemetry.provider.maximum_emitted_page_rows == 4);
    assert(telemetry.provider.logical_workspace_peak_bytes == 4096);
    assert(telemetry.provider.physical_workspace_peak_bytes == 2048);
    assert(telemetry.provider.cursor_launches !=
           telemetry.cursor_submissions);
  }
  assert(denied.allocations == 0);
  expect_lifetime_retired(lifetime);
  assert(!state.cancelled && state.cursor_released);
  assert(state.results_released == pages.size());
  assert(state.leases_released == pages.size() - 1);
  assert(state.quarantined_leases == 0);

  std::vector<std::uint64_t> second_queries{0, 0, 1, 1, 2, 2, 3, 3};
  std::vector<std::uint64_t> second_targets{1, 1, 0, 2, 1, 2, 0, 0};
  std::vector<double> second_distances{9, 1, 4, 4, 5, 1, 8, 2};
  std::vector<Page> second_pages{{0, 3, 2, false},
                                 {3, 3, 3, false},
                                 {6, 2, 4, true}};
  FakeSpatial second{context, stream, resource, 4, 3, 2, second_queries,
                     second_targets, second_distances, second_pages};
  second.reject_initial_capacity = false;
  auto second_key = nullable_int64({7, 8, 7, 9}, {}, stream, resource);
  ::cudf::table_view second_keys{{second_key->view()}};
  auto unsupported_mode = request_for(second, second_keys, 10);
  unsupported_mode.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_SPHEROID;
  expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] {
    (void)preflight_point_region_knn_average_top_k(unsupported_mode);
  });
  LifetimeState second_lifetime{context};
  DenialState second_denied;
  {
    CurrentResourceDenial denial{second_denied};
    auto result = execute_point_region_knn_average_top_k(
        request_for(second, second_keys, 10), stream, resource,
        lifetime_ops(second_lifetime), {lease_quarantine, &second},
        fake_ops(second), real_native_relational_ops());
    auto const view = result.view();
    assert(view.num_rows() == 3);
    auto actual_keys = copy_int64(view.column(0), stream);
    auto actual_averages = copy_double(view.column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((actual_keys == std::vector<std::int64_t>{9, 7, 8}));
    assert((actual_averages == std::vector<double>{5, 4, 4}));
  }
  assert(second_denied.allocations == 0);
  expect_lifetime_retired(second_lifetime);

  std::vector<Page> empty_pages{{0, 0, 1, true}};
  FakeSpatial empty{context, stream, resource, 1, 0, 1, {}, {}, {},
                    empty_pages};
  empty.reject_initial_capacity = false;
  auto empty_key = nullable_int64({0}, {0}, stream, resource);
  ::cudf::table_view empty_keys{{empty_key->view()}};
  auto empty_request = request_for(empty, empty_keys, 2);
  auto const empty_checked =
      preflight_point_region_knn_average_top_k(empty_request);
  assert(empty_checked.query_rows == 1 && empty_checked.target_rows == 0);
  LifetimeState empty_lifetime{context};
  DenialState empty_denied;
  {
    CurrentResourceDenial denial{empty_denied};
    auto result = execute_point_region_knn_average_top_k(
        empty_request, stream, resource,
        lifetime_ops(empty_lifetime), {lease_quarantine, &empty},
        fake_ops(empty), real_native_relational_ops());
    assert(result.view().num_columns() == 2);
    assert(result.view().num_rows() == 0);
    assert(result.telemetry().cursor_next_calls == 1);
    assert(result.telemetry().pages == 1);
    assert(result.telemetry().empty_active_pages == 0);
    assert(result.telemetry().empty_terminal_pages == 1);
    assert(result.telemetry().nonempty_pages == 0);
    assert(result.telemetry().checked_gather_calls == 0);
    assert(result.telemetry().checked_gather_rows == 0);
    assert(result.telemetry().emitted_rows == 0);
    assert(result.telemetry().neighbor_occurrences == 0);
  }
  assert(empty_denied.allocations == 0);
  expect_lifetime_retired(empty_lifetime);

  std::vector<Page> iterative_pages{
      {0, 0, 0, false}, {0, 0, 0, false}, {0, 0, 0, false},
      {0, 0, 0, false}, {0, 1, 1, true}};
  FakeSpatial iterative{context, stream, resource, 1, 1, 1,
                        {0}, {0}, {3.0}, iterative_pages};
  iterative.reject_initial_capacity = false;
  auto iterative_key = nullable_int64({123}, {}, stream, resource);
  ::cudf::table_view iterative_keys{{iterative_key->view()}};
  LifetimeState iterative_lifetime{context};
  DenialState iterative_denied;
  {
    CurrentResourceDenial denial{iterative_denied};
    auto result = execute_point_region_knn_average_top_k(
        request_for(iterative, iterative_keys, 1), stream, resource,
        lifetime_ops(iterative_lifetime), {lease_quarantine, &iterative},
        fake_ops(iterative), real_native_relational_ops());
    auto const view = result.view();
    auto actual_keys = copy_int64(view.column(0), stream);
    auto actual_averages = copy_double(view.column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((actual_keys == std::vector<std::int64_t>{123}));
    assert((actual_averages == std::vector<double>{3.0}));
    assert(result.telemetry().pages == 5);
    assert(result.telemetry().empty_active_pages == 4);
    assert(result.telemetry().empty_terminal_pages == 0);
    assert(result.telemetry().nonempty_pages == 1);
    assert(result.telemetry().checked_gather_calls == 1);
    assert(result.telemetry().checked_gather_rows == 1);
    assert(result.telemetry().emitted_rows == 1);
  }
  assert(iterative_denied.allocations == 0);
  expect_lifetime_retired(iterative_lifetime);

  std::vector<Page> stalled_pages{{0, 0, 0, false}};
  FakeSpatial stalled{context, stream, resource, 1, 1, 1,
                      {}, {}, {}, stalled_pages};
  stalled.reject_initial_capacity = false;
  stalled.advance_submissions = false;
  auto stalled_key = nullable_int64({321}, {}, stream, resource);
  ::cudf::table_view stalled_keys{{stalled_key->view()}};
  LifetimeState stalled_lifetime{context};
  DenialState stalled_denied;
  {
    CurrentResourceDenial denial{stalled_denied};
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
      (void)execute_point_region_knn_average_top_k(
          request_for(stalled, stalled_keys, 1), stream, resource,
          lifetime_ops(stalled_lifetime), {lease_quarantine, &stalled},
          fake_ops(stalled), real_native_relational_ops());
    });
  }
  assert(stalled_denied.allocations == 0);
  expect_lifetime_retired(stalled_lifetime);
  assert(stalled.cancelled && stalled.cursor_released);

  std::vector<std::uint64_t> hostile_queries{0, 99};
  std::vector<std::uint64_t> hostile_targets{0, 1};
  std::vector<double> hostile_distances{1, 2};
  std::vector<Page> hostile_pages{{0, 2, 2, true}};
  FakeSpatial hostile{context, stream, resource, 2, 2, 1, hostile_queries,
                      hostile_targets, hostile_distances, hostile_pages};
  hostile.reject_initial_capacity = false;
  auto hostile_key = nullable_int64({1, 2}, {}, stream, resource);
  ::cudf::table_view hostile_keys{{hostile_key->view()}};
  LifetimeState hostile_lifetime{context};
  DenialState hostile_denied;
  {
    CurrentResourceDenial denial{hostile_denied};
    expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [&] {
      (void)execute_point_region_knn_average_top_k(
          request_for(hostile, hostile_keys, 2), stream, resource,
          lifetime_ops(hostile_lifetime), {lease_quarantine, &hostile},
          fake_ops(hostile), real_native_relational_ops());
    });
  }
  assert(hostile_denied.allocations == 0);
  expect_lifetime_retired(hostile_lifetime);
  assert(hostile.cancelled && hostile.cursor_released);
  assert(hostile.results_released == 1);
  assert(hostile.leases_released == 1);
  assert(hostile.quarantined_leases == 0);

  std::vector<std::uint64_t> hostile_target_queries{0, 1};
  std::vector<std::uint64_t> hostile_target_rows{0, 99};
  FakeSpatial hostile_target{
      context, stream, resource, 2, 2, 1, hostile_target_queries,
      hostile_target_rows, hostile_distances, hostile_pages};
  hostile_target.reject_initial_capacity = false;
  LifetimeState hostile_target_lifetime{context};
  DenialState hostile_target_denied;
  {
    CurrentResourceDenial denial{hostile_target_denied};
    expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [&] {
      (void)execute_point_region_knn_average_top_k(
          request_for(hostile_target, hostile_keys, 2), stream, resource,
          lifetime_ops(hostile_target_lifetime),
          {lease_quarantine, &hostile_target}, fake_ops(hostile_target),
          real_native_relational_ops());
    });
  }
  assert(hostile_target_denied.allocations == 0);
  expect_lifetime_retired(hostile_target_lifetime);
  assert(hostile_target.cancelled && hostile_target.cursor_released);
  assert(hostile_target.results_released == 1);
  assert(hostile_target.leases_released == 1);
  assert(hostile_target.quarantined_leases == 0);
}

}

using namespace knn_average_top_k_test;

int main(int argc, char** argv)
{
  PrimaryContext primary;
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  ::cuda::stream_ref const stream_ref = stream;
  rmm::mr::cuda_memory_resource resource;
  if (argc == 4 && std::strcmp(argv[1], "--seed-sizing-failures") == 0) {
    auto const caller = std::strcmp(argv[2], "query") == 0 ? 0
                      : std::strcmp(argv[2], "count") == 0 ? 1 : 2;
    assert(caller != 2 || std::strcmp(argv[2], "select") == 0);
    auto const code = std::strcmp(argv[3], "oom") == 0
                          ? cudaErrorMemoryAllocation : cudaErrorInvalidValue;
    assert(code != cudaErrorInvalidValue || std::strcmp(argv[3], "invalid-value") == 0);
    seed_sizing_cuda_failures(
        stream_ref, rmm::device_async_resource_ref{resource}, caller, code);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--lease-failure") == 0) {
    failed_lease_release_is_quarantined_and_retryable(
        primary.get(), stream_ref,
        rmm::device_async_resource_ref{resource});
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--cccl-compaction-only") == 0) {
    stable_cccl_average_compaction(
        stream_ref, rmm::device_async_resource_ref{resource});
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--real-provider-only") == 0) {
    real_provider_matches_oracle_for_every_k(
        primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
    real_index_over_another_geometry_is_refused(
        primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--seed-group-gather-only") == 0) {
    seed_threshold_follows_permuted_group_labels(
        stream_ref, rmm::device_async_resource_ref{resource});
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--tolerance") == 0) {
    g_ordered_average = false;
  } else {
    assert(argc == 1);
  }
  seed_candidates_match_input_order_statistics(
      stream_ref, rmm::device_async_resource_ref{resource});
  canonical_hostile_and_second_caller(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  selected_domain_shares_the_exact_cursor_drain(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  two_selected_drains_share_state_and_telemetry(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  seed_threshold_follows_permuted_group_labels(
      stream_ref, rmm::device_async_resource_ref{resource});
  group_mean_scores_bound_the_exact_mean(
      stream_ref, rmm::device_async_resource_ref{resource});
  extrema_fold_refuses_signed_zero(
      stream_ref, rmm::device_async_resource_ref{resource});
  automatic_branch_bound_composition(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  injective_keys_decide_branch_bound(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  group_branch_bound_evaluates_whole_groups(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  wide_groups_prune_on_mean_certificates(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  maximum_prunes_on_maximum_certificates(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  automatic_branch_capacity_reset_and_failures(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  initial_done_and_telemetry_mutations_fail_closed(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  failed_lease_release_is_quarantined_and_retryable(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  stable_cccl_average_compaction(
      stream_ref, rmm::device_async_resource_ref{resource});
  exact_postgresql_float8_semantics(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  real_provider_matches_oracle_for_every_k(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  real_index_over_another_geometry_is_refused(
      primary.get(), stream_ref, rmm::device_async_resource_ref{resource});
  return 0;
}
