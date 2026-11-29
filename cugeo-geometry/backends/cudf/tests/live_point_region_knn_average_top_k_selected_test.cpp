// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_point_region_knn_average_top_k_fake.hpp"

namespace knn_average_top_k_test {

void selected_domain_shares_the_exact_cursor_drain(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  std::vector<std::uint64_t> const queries{0, 1, 2, 3, 4, 5};
  std::vector<std::uint64_t> const targets(queries.size(), 0);
  std::vector<double> const distances{1.0e16, 1.0, -1.0e16, 5.0, 9.0,
                                      7.0};
  auto key = nullable_int64({10, 10, 10, 20, 30, 20}, {}, stream, resource);
  ::cudf::table_view keys{{key->view()}};

  FakeSpatial exhaustive{
      context, stream, resource, 6, 2, 1, queries, targets, distances,
      {{0, 2, 2, false}, {2, 2, 4, false}, {4, 2, 6, true}}};
  exhaustive.reject_initial_capacity = false;
  LifetimeState exhaustive_lifetime{context};
  DenialState exhaustive_denied;
  std::vector<std::int64_t> exhaustive_keys;
  std::vector<double> exhaustive_averages;
  {
    CurrentResourceDenial denial{exhaustive_denied};
    auto exhaustive_ops = fake_ops(exhaustive);
    exhaustive_ops.cursor_create_selected_device = nullptr;
    auto result = execute_point_region_knn_average_top_k(
        request_for(exhaustive, keys, 8), stream, resource,
        lifetime_ops(exhaustive_lifetime),
        {lease_quarantine, &exhaustive}, exhaustive_ops,
        real_native_relational_ops());
    exhaustive_keys = copy_int64(result.view().column(0), stream);
    exhaustive_averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
  }
  assert(exhaustive_denied.allocations == 0);
  expect_lifetime_retired(exhaustive_lifetime);
  assert((exhaustive_keys == std::vector<std::int64_t>{30, 20, 10}));
  // Group 10 holds 1e16, 1, -1e16: the ordered fold loses the 1, the exact
  // sum keeps it.
  assert((exhaustive_averages ==
          std::vector<double>{9.0, 6.0, g_ordered_average ? 0.0 : 1.0 / 3.0}));
  assert(exhaustive.cursor_creations == 1 &&
         exhaustive.cursor_releases == 1 &&
         exhaustive.cursor_cancellations == 0);

  FakeSpatial selected{
      context, stream, resource, 6, 2, 1, queries, targets, distances, {}};
  selected.reject_initial_capacity = false;
  selected.selected_runs = {{queries,
                             {{0, 2, 2, false},
                              {2, 2, 4, false},
                              {4, 2, 6, true}}}};
  DeviceSelection selection{queries, context, stream, resource};
  auto selection_plan = single_drain_plan(selection.get());
  auto selected_request = request_for(selected, keys, 8);
  selected_request.cursor_drain_plan = &selection_plan;
  LifetimeState selected_lifetime{context};
  DenialState selected_denied;
  {
    CurrentResourceDenial denial{selected_denied};
    auto result = execute_point_region_knn_average_top_k(
        selected_request, stream, resource, lifetime_ops(selected_lifetime),
        {lease_quarantine, &selected}, fake_ops(selected),
        real_native_relational_ops());
    auto selected_keys = copy_int64(result.view().column(0), stream);
    auto selected_averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert(selected_keys == exhaustive_keys);
    assert(selected_averages.size() == exhaustive_averages.size());
    for (std::size_t row = 0; row < selected_averages.size(); ++row) {
      assert(std::bit_cast<std::uint64_t>(selected_averages[row]) ==
             std::bit_cast<std::uint64_t>(exhaustive_averages[row]));
    }
    auto const& telemetry = result.telemetry();
    assert(telemetry.pages == 3 && telemetry.nonempty_pages == 3);
    assert(telemetry.cursor_next_calls == 3);
    assert(telemetry.capacity_retries == 0);
    assert(telemetry.checked_gather_calls == 3);
    assert(telemetry.checked_gather_rows == 6);
    assert(telemetry.neighbor_occurrences == 6);
    assert(telemetry.cursor_submissions == 3);
    assert(telemetry.provider.query_count == 6);
    assert(telemetry.provider.completed_query_rows == 6);
    assert(telemetry.provider.index_preparation_count == 1);
    assert(telemetry.provider.index_reuse_count == 1);
    assert(telemetry.provider.query_tiles == 1);
    assert(telemetry.provider.radius_rounds == 13);
    assert(telemetry.provider.tree_node_visits == 24);
    assert(telemetry.provider.bbox_candidate_pairs == 18);
    assert(telemetry.provider.refinement_pairs == 12);
    assert(telemetry.provider.finite_distance_pairs == 6);
    assert(telemetry.provider.emitted_pairs == 6);
    assert(telemetry.provider.cursor_launches == 10);
  }
  assert(selected_denied.allocations == 0);
  expect_lifetime_retired(selected_lifetime);
  assert(selected.cursor_creations == 1 &&
         selected.selected_cursor_creations == 1 &&
         selected.cursor_releases == 1 && selected.cursor_cancellations == 0);
  assert(selected.results_released == 3 && selected.leases_released == 3);

  FakeSpatial sparse{context,
                     stream,
                     resource,
                     6,
                     2,
                     1,
                     {1, 3, 5},
                     {0, 0, 0},
                     {1.0, 5.0, 7.0},
                     {}};
  sparse.reject_initial_capacity = false;
  sparse.selected_runs = {
      {{1, 3, 5}, {{0, 2, 2, false}, {2, 1, 3, true}}}};
  DeviceSelection sparse_selection{{1, 3, 5}, context, stream, resource};
  auto sparse_plan = single_drain_plan(sparse_selection.get());
  auto sparse_request = request_for(sparse, keys, 8);
  sparse_request.cursor_drain_plan = &sparse_plan;
  LifetimeState sparse_lifetime{context};
  DenialState sparse_denied;
  {
    CurrentResourceDenial denial{sparse_denied};
    auto result = execute_point_region_knn_average_top_k(
        sparse_request, stream, resource, lifetime_ops(sparse_lifetime),
        {lease_quarantine, &sparse}, fake_ops(sparse),
        real_native_relational_ops());
    auto const sparse_keys = copy_int64(result.view().column(0), stream);
    auto const sparse_averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((sparse_keys == std::vector<std::int64_t>{20, 10}));
    assert((sparse_averages == std::vector<double>{6.0, 1.0}));
    assert(result.telemetry().checked_gather_rows == 3);
    assert(result.telemetry().provider.query_count == 3);
    assert(result.telemetry().provider.index_reuse_count == 1);
  }
  assert(sparse_denied.allocations == 0);
  expect_lifetime_retired(sparse_lifetime);
  assert(sparse.cursor_creations == 1 &&
         sparse.selected_cursor_creations == 1 &&
         sparse.cursor_releases == 1 && sparse.cursor_cancellations == 0);

  for (auto const& invalid_rows :
       {std::vector<std::uint64_t>{0, 0},
        std::vector<std::uint64_t>{1, 0},
        std::vector<std::uint64_t>{0, 2}}) {
    FakeSpatial invalid{context, stream, resource, 2, 1, 1,
                        {}, {}, {}, {}};
    invalid.reject_initial_capacity = false;
    auto invalid_key = nullable_int64({1, 2}, {}, stream, resource);
    ::cudf::table_view invalid_keys{{invalid_key->view()}};
    DeviceSelection invalid_selection{invalid_rows, context, stream, resource};
    auto invalid_plan = single_drain_plan(invalid_selection.get());
    auto invalid_request = request_for(invalid, invalid_keys, 2);
    invalid_request.cursor_drain_plan = &invalid_plan;
    LifetimeState invalid_lifetime{context};
    DenialState invalid_denied;
    {
      CurrentResourceDenial denial{invalid_denied};
      expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
        (void)execute_point_region_knn_average_top_k(
            invalid_request, stream, resource,
            lifetime_ops(invalid_lifetime), {lease_quarantine, &invalid},
            fake_ops(invalid), real_native_relational_ops());
      });
    }
    assert(invalid_denied.allocations == 0);
    expect_lifetime_retired(invalid_lifetime);
    assert(invalid.cursor_creations == 0 && invalid.cursor_releases == 0 &&
           invalid.cursor_cancellations == 0);
  }

  FakeSpatial empty{context, stream, resource, 2, 1, 1, {}, {}, {}, {}};
  empty.reject_initial_capacity = false;
  empty.initially_done = true;
  empty.selected_runs = {{{}, {}}};
  DeviceSelection empty_selection{{}, context, stream, resource};
  auto empty_plan = single_drain_plan(empty_selection.get());
  auto empty_key = nullable_int64({1, 2}, {}, stream, resource);
  ::cudf::table_view empty_keys{{empty_key->view()}};
  auto empty_request = request_for(empty, empty_keys, 2);
  empty_request.cursor_drain_plan = &empty_plan;
  LifetimeState empty_lifetime{context};
  DenialState empty_denied;
  {
    CurrentResourceDenial denial{empty_denied};
    auto result = execute_point_region_knn_average_top_k(
        empty_request, stream, resource, lifetime_ops(empty_lifetime),
        {lease_quarantine, &empty}, fake_ops(empty),
        real_native_relational_ops());
    assert(result.view().num_rows() == 0);
    assert(result.telemetry().pages == 0);
    assert(result.telemetry().provider.query_count == 0);
    assert(result.telemetry().provider.index_reuse_count == 1);
  }
  assert(empty_denied.allocations == 0);
  expect_lifetime_retired(empty_lifetime);
  assert(empty.cursor_creations == 1 &&
         empty.selected_cursor_creations == 1 && empty.cursor_releases == 1 &&
         empty.cursor_cancellations == 0 && empty.results_released == 0 &&
         empty.leases_released == 0);

  FakeSpatial cleanup{context, stream, resource, 2, 1, 1,
                      {0, 99}, {0, 0}, {1.0, 2.0}, {}};
  cleanup.reject_initial_capacity = false;
  cleanup.selected_runs = {{{0, 1},
                            {{0, 1, 1, false}, {1, 1, 2, true}}}};
  auto cleanup_key = nullable_int64({8, 9}, {}, stream, resource);
  ::cudf::table_view cleanup_keys{{cleanup_key->view()}};
  DeviceSelection cleanup_selection{{0, 1}, context, stream, resource};
  auto cleanup_plan = single_drain_plan(cleanup_selection.get());
  auto cleanup_request = request_for(cleanup, cleanup_keys, 2);
  cleanup_request.cursor_drain_plan = &cleanup_plan;
  LifetimeState cleanup_lifetime{context};
  DenialState cleanup_denied;
  {
    CurrentResourceDenial denial{cleanup_denied};
    expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [&] {
      (void)execute_point_region_knn_average_top_k(
          cleanup_request, stream, resource, lifetime_ops(cleanup_lifetime),
          {lease_quarantine, &cleanup}, fake_ops(cleanup),
          real_native_relational_ops());
    });
  }
  assert(cleanup_denied.allocations == 0);
  expect_lifetime_retired(cleanup_lifetime);
  assert(cleanup.cursor_creations == 1 && cleanup.cursor_releases == 1 &&
         cleanup.cursor_cancellations == 1);
  assert(cleanup.results_released == 2 && cleanup.leases_released == 2 &&
         cleanup.quarantined_leases == 0);
}

void two_selected_drains_share_state_and_telemetry(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  std::vector<std::uint64_t> const exhaustive_queries{0, 1, 2, 3, 4, 5};
  std::vector<std::uint64_t> const targets(6, 0);
  std::vector<double> const exhaustive_distances{1.0e16, 1.0, -1.0e16,
                                                 5.0, 9.0, 7.0};
  auto key = nullable_int64({10, 20, 30, 40, 50, 60}, {}, stream, resource);
  ::cudf::table_view keys{{key->view()}};

  FakeSpatial exhaustive{
      context, stream, resource, 6, 1, 1, exhaustive_queries, targets,
      exhaustive_distances,
      {{0, 1, 1, false}, {1, 3, 4, false}, {4, 2, 6, true}}};
  exhaustive.reject_initial_capacity = false;
  LifetimeState exhaustive_lifetime{context};
  std::vector<std::int64_t> exhaustive_keys;
  std::vector<double> exhaustive_averages;
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(exhaustive, keys, 8), stream, resource,
        lifetime_ops(exhaustive_lifetime), {lease_quarantine, &exhaustive},
        fake_ops(exhaustive), real_native_relational_ops());
    exhaustive_keys = copy_int64(result.view().column(0), stream);
    exhaustive_averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
  }
  expect_lifetime_retired(exhaustive_lifetime);

  std::vector<std::uint64_t> const selected_queries{0, 2, 4, 1, 3, 5};
  std::vector<double> const selected_distances{1.0e16, -1.0e16, 9.0,
                                               1.0, 5.0, 7.0};
  FakeSpatial selected{context, stream, resource, 6, 1, 1,
                       selected_queries, targets, selected_distances, {}};
  selected.reject_initial_capacity = false;
  selected.selected_runs = {
      {{0, 2, 4}, {{0, 1, 1, false}, {1, 2, 3, true}}},
      {{1, 3, 5}, {{3, 2, 2, false}, {5, 1, 3, true}}},
  };
  DeviceSelection seed{{0, 2, 4}, context, stream, resource};
  DeviceSelection survivors{{1, 3, 5}, context, stream, resource};
  auto plan = two_drain_plan(seed.get(), survivors.get());
  auto request = request_for(selected, keys, 8);
  request.cursor_drain_plan = &plan;
  LifetimeState selected_lifetime{context};
  DenialState selected_denied;
  {
    CurrentResourceDenial denial{selected_denied};
    auto result = execute_point_region_knn_average_top_k(
        request, stream, resource, lifetime_ops(selected_lifetime),
        {lease_quarantine, &selected}, fake_ops(selected),
        real_native_relational_ops());
    auto const selected_keys = copy_int64(result.view().column(0), stream);
    auto const selected_averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert(selected_keys == exhaustive_keys);
    assert(selected_averages.size() == exhaustive_averages.size());
    for (std::size_t row = 0; row < selected_averages.size(); ++row) {
      assert(std::bit_cast<std::uint64_t>(selected_averages[row]) ==
             std::bit_cast<std::uint64_t>(exhaustive_averages[row]));
    }
    auto const& telemetry = result.telemetry();
    assert(telemetry.pages == 4 && telemetry.nonempty_pages == 4);
    assert(telemetry.cursor_next_calls == 4);
    assert(telemetry.checked_gather_calls == 4);
    assert(telemetry.checked_gather_rows == 6);
    assert(telemetry.cursor_submissions == 4);
    assert(telemetry.provider.query_count == 6);
    assert(telemetry.provider.completed_query_rows == 6);
    assert(telemetry.provider.index_preparation_count == 1);
    assert(telemetry.provider.index_reuse_count == 2);
    // Each three-query domain asks for its 3 pairs, not the request's 8.
    assert(telemetry.provider.requested_pair_capacity == 3);
    assert(telemetry.provider.effective_pair_capacity == 3);
    assert(telemetry.provider.maximum_emitted_page_rows == 2);
    assert(telemetry.provider.query_tiles == 2);
    assert(telemetry.provider.radius_rounds == 20);
    assert(telemetry.provider.tree_node_visits == 24);
    assert(telemetry.provider.bbox_candidate_pairs == 18);
    assert(telemetry.provider.refinement_pairs == 12);
    assert(telemetry.provider.finite_distance_pairs == 6);
    assert(telemetry.provider.emitted_pairs == 6);
    assert(telemetry.provider.cursor_launches == 14);
    assert(telemetry.provider.logical_workspace_peak_bytes == 4096);
    assert(telemetry.provider.physical_workspace_peak_bytes == 2048);
  }
  assert(selected_denied.allocations == 0);
  expect_lifetime_retired(selected_lifetime);
  assert(selected.cursor_creations == 2 &&
         selected.selected_cursor_creations == 2 &&
         selected.cursor_releases == 2 && selected.cursor_cancellations == 0);
  assert(selected.results_released == 4 && selected.leases_released == 4);
  assert(selected.telemetry_reports == 2 &&
         selected.reported_index_reuses[0] == 1 &&
         selected.reported_index_reuses[1] == 2 &&
         selected.reported_maximum_pages[0] == 2 &&
         selected.reported_maximum_pages[1] == 2);

  FakeSpatial empty_second{context, stream, resource, 2, 1, 1,
                           {0, 1}, {0, 0}, {2.0, 4.0}, {}};
  empty_second.reject_initial_capacity = false;
  empty_second.selected_runs = {
      {{0, 1}, {{0, 2, 2, true}}},
      {{}, {}},
  };
  auto empty_key = nullable_int64({1, 2}, {}, stream, resource);
  ::cudf::table_view empty_keys{{empty_key->view()}};
  DeviceSelection nonempty{{0, 1}, context, stream, resource};
  DeviceSelection empty{{}, context, stream, resource};
  auto empty_plan = two_drain_plan(nonempty.get(), empty.get());
  auto empty_request = request_for(empty_second, empty_keys, 2);
  empty_request.cursor_drain_plan = &empty_plan;
  LifetimeState empty_lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        empty_request, stream, resource, lifetime_ops(empty_lifetime),
        {lease_quarantine, &empty_second}, fake_ops(empty_second),
        real_native_relational_ops());
    assert(result.telemetry().provider.query_count == 2);
    assert(result.telemetry().provider.completed_query_rows == 2);
    assert(result.telemetry().provider.index_reuse_count == 2);
    assert(result.telemetry().pages == 1);
  }
  expect_lifetime_retired(empty_lifetime);
  assert(empty_second.cursor_creations == 2 &&
         empty_second.cursor_releases == 2 &&
         empty_second.cursor_cancellations == 0);
  assert(empty_second.telemetry_reports == 2 &&
         empty_second.reported_index_reuses[0] == 1 &&
         empty_second.reported_index_reuses[1] == 2 &&
         empty_second.reported_maximum_pages[0] == 2 &&
         empty_second.reported_maximum_pages[1] == 0);

  FakeSpatial overlap{context, stream, resource, 4, 1, 1,
                      {0, 2, 2, 3}, {0, 0, 0, 0},
                      {1.0, 2.0, 2.0, 3.0}, {}};
  overlap.reject_initial_capacity = false;
  overlap.selected_runs = {
      {{0, 2}, {{0, 2, 2, true}}},
      {{2, 3}, {{2, 2, 2, true}}},
  };
  auto overlap_key = nullable_int64({1, 2, 3, 4}, {}, stream, resource);
  ::cudf::table_view overlap_keys{{overlap_key->view()}};
  DeviceSelection overlap_seed{{0, 2}, context, stream, resource};
  DeviceSelection overlap_survivors{{2, 3}, context, stream, resource};
  auto overlap_plan =
      two_drain_plan(overlap_seed.get(), overlap_survivors.get());
  auto overlap_request = request_for(overlap, overlap_keys, 4);
  overlap_request.cursor_drain_plan = &overlap_plan;
  LifetimeState overlap_lifetime{context};
  expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [&] {
    (void)execute_point_region_knn_average_top_k(
        overlap_request, stream, resource, lifetime_ops(overlap_lifetime),
        {lease_quarantine, &overlap}, fake_ops(overlap),
        real_native_relational_ops());
  });
  expect_lifetime_retired(overlap_lifetime);
  assert(overlap.cursor_creations == 2 && overlap.cursor_releases == 2 &&
         overlap.cursor_cancellations == 1);

  auto missing_proof_plan = overlap_plan;
  missing_proof_plan.assurance = PointRegionKnnCursorDrainAssurance::none;
  auto missing_proof_request = overlap_request;
  missing_proof_request.cursor_drain_plan = &missing_proof_plan;
  expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] {
    (void)preflight_point_region_knn_average_top_k(missing_proof_request);
  });

  FakeSpatial noninjective{context, stream, resource, 2, 1, 1,
                           {}, {}, {}, {}};
  noninjective.reject_initial_capacity = false;
  auto duplicate_key = nullable_int64({7, 7}, {}, stream, resource);
  ::cudf::table_view duplicate_keys{{duplicate_key->view()}};
  DeviceSelection first{{0}, context, stream, resource};
  DeviceSelection second{{1}, context, stream, resource};
  auto noninjective_plan = two_drain_plan(first.get(), second.get());
  auto noninjective_request = request_for(noninjective, duplicate_keys, 2);
  noninjective_request.cursor_drain_plan = &noninjective_plan;
  LifetimeState noninjective_lifetime{context};
  expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [&] {
    (void)execute_point_region_knn_average_top_k(
        noninjective_request, stream, resource,
        lifetime_ops(noninjective_lifetime),
        {lease_quarantine, &noninjective}, fake_ops(noninjective),
        real_native_relational_ops());
  });
  expect_lifetime_retired(noninjective_lifetime);
  assert(noninjective.cursor_creations == 0);

  FakeSpatial hostile{context, stream, resource, 2, 1, 1,
                      {0, 99}, {0, 0}, {1.0, 2.0}, {}};
  hostile.reject_initial_capacity = false;
  hostile.selected_runs = {
      {{0}, {{0, 1, 1, true}}},
      {{1}, {{1, 1, 1, true}}},
  };
  auto hostile_key = nullable_int64({8, 9}, {}, stream, resource);
  ::cudf::table_view hostile_keys{{hostile_key->view()}};
  DeviceSelection hostile_first{{0}, context, stream, resource};
  DeviceSelection hostile_second{{1}, context, stream, resource};
  auto hostile_plan =
      two_drain_plan(hostile_first.get(), hostile_second.get());
  auto hostile_request = request_for(hostile, hostile_keys, 2);
  hostile_request.cursor_drain_plan = &hostile_plan;
  LifetimeState hostile_lifetime{context};
  expect_status(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, [&] {
    (void)execute_point_region_knn_average_top_k(
        hostile_request, stream, resource, lifetime_ops(hostile_lifetime),
        {lease_quarantine, &hostile}, fake_ops(hostile),
        real_native_relational_ops());
  });
  expect_lifetime_retired(hostile_lifetime);
  assert(hostile.cursor_creations == 2 && hostile.cursor_releases == 2 &&
         hostile.cursor_cancellations == 1);
  assert(hostile.results_released == 2 && hostile.leases_released == 2 &&
         hostile.quarantined_leases == 0);

  FakeSpatial quarantined{context, stream, resource, 2, 1, 1,
                          {0, 1}, {0, 0}, {1.0, 2.0}, {}};
  quarantined.reject_initial_capacity = false;
  quarantined.fail_lease_release_call = 2;
  quarantined.selected_runs = {
      {{0}, {{0, 1, 1, true}}},
      {{1}, {{1, 1, 1, true}}},
  };
  DeviceSelection quarantine_first{{0}, context, stream, resource};
  DeviceSelection quarantine_second{{1}, context, stream, resource};
  auto quarantine_plan =
      two_drain_plan(quarantine_first.get(), quarantine_second.get());
  auto quarantine_request = request_for(quarantined, hostile_keys, 2);
  quarantine_request.cursor_drain_plan = &quarantine_plan;
  LifetimeState quarantine_lifetime{context};
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)execute_point_region_knn_average_top_k(
        quarantine_request, stream, resource,
        lifetime_ops(quarantine_lifetime),
        {lease_quarantine, &quarantined}, fake_ops(quarantined),
        real_native_relational_ops());
  });
  expect_lifetime_retired(quarantine_lifetime);
  assert(quarantined.cursor_creations == 2 &&
         quarantined.cursor_releases == 2 &&
         quarantined.cursor_cancellations == 1 &&
         quarantined.results_released == 2 &&
         quarantined.leases_released == 2 &&
         quarantined.quarantined_leases == 1 &&
         quarantined.quarantined_lease ==
             reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&quarantined));
  cugeo_geometry_cuda_diagnostic diagnostic{};
  diagnostic.struct_size = sizeof(diagnostic);
  assert(fake_lease_release(&quarantined, quarantined.quarantined_lease,
                            &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  quarantined.quarantined_lease = nullptr;
}

}
