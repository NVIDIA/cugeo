// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_point_region_knn_average_top_k_fake.hpp"

#include <cstdio>
#include <functional>

#include "stage_plan/stage_exact_float8.hpp"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

namespace knn_average_top_k_test {

void seed_candidates_match_input_order_statistics(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  auto const inf = std::numeric_limits<double>::infinity();
  auto const max = std::numeric_limits<double>::max();
  std::vector<std::vector<double>> const cases{
      {inf, max, 1},
      {max, inf, 1, inf, -max, -inf},
      {inf, inf, inf, max, max, 0},
      {inf, inf, inf},
      {max, 1, max, -max, -1},
      {-inf, -max, -inf, -max},
      {-inf, -inf, -inf},
      {1, -0.0, 0.0, -1, -max, -inf},
      {-max, 7, 7, 1, -max},
      {inf, max, 0.0, -0.0, -max, -inf}};
  // The seed ABI retains every tie at the limit-th largest input score and
  // compacts rows in ascending order, preserving each row's score bits.
  for (auto const& scores : cases) {
    auto sorted = scores;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>{});
    for (std::uint64_t limit = 1; limit <= scores.size(); ++limit) {
      std::vector<std::uint64_t> expected_rows;
      std::vector<double> expected_scores;
      for (std::size_t row = 0; row < scores.size(); ++row) {
        if (scores[row] >= sorted[limit - 1]) {
          expected_rows.push_back(row);
          expected_scores.push_back(scores[row]);
        }
      }
      std::uint64_t bytes{};
      assert(cugeo_geometry_cudf_query_knn_upper_seed_scratch(
                 scores.size(), limit, &bytes, stream.get()) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      rmm::device_buffer scratch{bytes, stream, resource};
      rmm::device_buffer input{scores.size() * sizeof(double), stream, resource};
      rmm::device_buffer count{sizeof(std::uint64_t), stream, resource};
      rmm::device_buffer rows{scores.size() * sizeof(std::uint64_t), stream, resource};
      rmm::device_buffer values{input.size(), stream, resource};
      runtime(cudaMemcpyAsync(input.data(), scores.data(), input.size(),
                              cudaMemcpyHostToDevice, stream.get()));
      assert(cugeo_geometry_cudf_launch_count_knn_upper_seed_candidates(
                 static_cast<double const*>(input.data()), scores.size(), limit,
                 static_cast<std::uint64_t*>(count.data()), scratch.data(),
                 bytes, stream.get()) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      std::uint64_t actual_count{};
      runtime(cudaMemcpyAsync(&actual_count, count.data(), sizeof(actual_count),
                              cudaMemcpyDeviceToHost, stream.get()));
      runtime(cudaStreamSynchronize(stream.get()));
      assert(actual_count >= limit && actual_count <= scores.size());
      assert(cugeo_geometry_cudf_launch_select_knn_upper_seed_candidates(
                 static_cast<double const*>(input.data()), scores.size(), limit,
                 actual_count, static_cast<std::uint64_t*>(rows.data()),
                 static_cast<double*>(values.data()),
                 static_cast<std::uint64_t*>(count.data()), scratch.data(),
                 bytes, stream.get()) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      std::uint64_t selected_count{};
      std::vector<std::uint64_t> actual_rows(actual_count);
      std::vector<double> actual_scores(actual_count);
      runtime(cudaMemcpyAsync(&selected_count, count.data(), sizeof(selected_count),
                              cudaMemcpyDeviceToHost, stream.get()));
      runtime(cudaMemcpyAsync(actual_rows.data(), rows.data(),
                              actual_rows.size() * sizeof(std::uint64_t),
                              cudaMemcpyDeviceToHost, stream.get()));
      runtime(cudaMemcpyAsync(actual_scores.data(), values.data(),
                              actual_scores.size() * sizeof(double),
                              cudaMemcpyDeviceToHost, stream.get()));
      runtime(cudaStreamSynchronize(stream.get()));
      if (actual_count != expected_rows.size()) {
        std::fprintf(stderr, "seed candidates: rows=%zu limit=%llu expected=%zu actual=%llu IDs:",
                     scores.size(), static_cast<unsigned long long>(limit),
                     expected_rows.size(), static_cast<unsigned long long>(actual_count));
        for (auto row : actual_rows) {
          std::fprintf(stderr, " %llu", static_cast<unsigned long long>(row));
        }
        std::fprintf(stderr, "\n");
      }
      assert(actual_count == expected_rows.size());
      assert(selected_count == expected_rows.size());
      assert(actual_rows == expected_rows);
      for (std::size_t row = 0; row < actual_scores.size(); ++row) {
        assert(std::bit_cast<std::uint64_t>(actual_scores[row]) ==
               std::bit_cast<std::uint64_t>(expected_scores[row]));
      }
    }
  }
}

void seed_sizing_cuda_failures(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    int caller, cudaError_t code)
{
  using cugeo::geometry::cuda::test_support::seam_symbol;
  constexpr char const* hint = "preload cugeo_geometry_cudf_cuda_launch_faults";
  auto const arm = seam_symbol<void (*)(std::uint64_t, int)>(
      "attribute_fault_arm", hint);
  auto const disarm = seam_symbol<void (*)()>("launch_fault_disarm", hint);
  auto const fired = seam_symbol<int (*)()>("launch_fault_fired", hint);
  auto const calls = seam_symbol<std::uint64_t (*)()>("launch_fault_launches", hint);
  constexpr std::uint64_t rows = 4096;
  constexpr std::uint64_t limit = 8;
  std::uint64_t bytes{};
  // CUB caches attribute-query errors, so each registered case runs in a
  // fresh process, without a sizing query before the injection is armed.
  rmm::device_buffer scratch{std::size_t{1} << 20, stream, resource};
  rmm::device_buffer bounds{rows * sizeof(double), stream, resource};
  rmm::device_buffer selected{rows * sizeof(std::uint64_t), stream, resource};
  rmm::device_buffer selected_bounds{rows * sizeof(double), stream, resource};
  rmm::device_buffer count{sizeof(std::uint64_t), stream, resource};
  runtime(cudaMemsetAsync(bounds.data(), 0, bounds.size(), stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  auto const invoke = [&](bool valid) {
    auto const k = valid ? limit : 0;
    if (caller == 0) {
      return cugeo_geometry_cudf_query_knn_upper_seed_scratch(rows, k, &bytes, stream.get());
    }
    if (caller == 1) {
      return cugeo_geometry_cudf_launch_count_knn_upper_seed_candidates(
          static_cast<double const*>(bounds.data()), rows, k,
          static_cast<std::uint64_t*>(count.data()), scratch.data(),
          scratch.size(), stream.get());
    }
    return cugeo_geometry_cudf_launch_select_knn_upper_seed_candidates(
        static_cast<double const*>(bounds.data()), rows, k, rows,
        static_cast<std::uint64_t*>(selected.data()),
        static_cast<double*>(selected_bounds.data()),
        static_cast<std::uint64_t*>(count.data()), scratch.data(),
        scratch.size(), stream.get());
  };
  // The native CUDA status contract classifies exhaustion as retryable and
  // every other CUDA failure as internal; invalid arguments decide first.
  arm(1, static_cast<int>(code));
  assert(invoke(false) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(fired() == 0);
  auto const expected = code == cudaErrorMemoryAllocation
                            ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
                            : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  auto const status = invoke(true);
  assert(fired() != 0 && calls() != 0);
  disarm();
  assert(status == expected);
  assert(cudaPeekAtLastError() == cudaSuccess);
}

void initial_done_and_telemetry_mutations_fail_closed(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  FakeSpatial initial_done{context, stream, resource, 0, 0, 1,
                           {}, {}, {}, {}};
  initial_done.reject_initial_capacity = false;
  initial_done.initially_done = true;
  auto no_keys = nullable_int64({}, {}, stream, resource);
  ::cudf::table_view no_key_table{{no_keys->view()}};
  LifetimeState initial_done_lifetime{context};
  DenialState initial_done_denied;
  {
    CurrentResourceDenial denial{initial_done_denied};
    auto result = execute_point_region_knn_average_top_k(
        request_for(initial_done, no_key_table, 1), stream, resource,
        lifetime_ops(initial_done_lifetime),
        {lease_quarantine, &initial_done}, fake_ops(initial_done),
        real_native_relational_ops());
    assert(result.view().num_columns() == 2);
    assert(result.view().num_rows() == 0);
    auto const& telemetry = result.telemetry();
    assert(telemetry.cursor_next_calls == 0);
    assert(telemetry.pages == 0);
    assert(telemetry.capacity_retries == 0);
    assert(telemetry.empty_active_pages == 0);
    assert(telemetry.empty_terminal_pages == 0);
    assert(telemetry.nonempty_pages == 0);
    assert(telemetry.maximum_page_rows == 0);
    assert(telemetry.checked_gather_calls == 0);
    assert(telemetry.checked_gather_rows == 0);
    assert(telemetry.emitted_rows == 0);
    assert(telemetry.neighbor_occurrences == 0);
    assert(telemetry.grouped_rows == 0);
    assert(telemetry.final_rows == 0);
    assert(telemetry.cursor_submissions == 0);
    assert(telemetry.spatial_logical_peak_bytes == 0);
    assert(telemetry.spatial_physical_peak_bytes == 0);
    assert(telemetry.provider.index_preparation_count == 1);
    assert(telemetry.provider.index_reuse_count == 1);
    assert(telemetry.provider.requested_pair_capacity == 0);
    assert(telemetry.provider.effective_pair_capacity == 0);
    assert(telemetry.provider.maximum_emitted_page_rows == 0);
    assert(telemetry.provider.admitted_query_tile_rows == 0);
    assert(telemetry.provider.query_tiles == 0);
    assert(telemetry.provider.completed_query_rows == 0);
    assert(telemetry.provider.radius_rounds == 0);
    assert(telemetry.provider.exhaustive_rounds == 0);
    assert(telemetry.provider.tree_node_visits == 0);
    assert(telemetry.provider.bbox_candidate_pairs == 0);
    assert(telemetry.provider.refinement_pairs == 0);
    assert(telemetry.provider.finite_distance_pairs == 0);
    assert(telemetry.provider.emitted_pairs == 0);
    assert(telemetry.provider.null_query_rows == 0);
    assert(telemetry.provider.empty_query_rows == 0);
    assert(telemetry.provider.inactive_target_rows == 0);
    assert(telemetry.provider.cursor_launches == 0);
    assert(telemetry.provider.logical_workspace_peak_bytes == 0);
    assert(telemetry.provider.physical_workspace_peak_bytes == 0);
  }
  assert(initial_done_denied.allocations == 0);
  expect_lifetime_retired(initial_done_lifetime);
  assert(!initial_done.cancelled && initial_done.cursor_released);
  assert(initial_done.results_released == 0);
  assert(initial_done.leases_released == 0);

  std::vector<Page> const one_page{{0, 1, 1, true}};
  auto one_key = nullable_int64({42}, {}, stream, resource);
  ::cudf::table_view one_key_table{{one_key->view()}};

  FakeSpatial extra_batch{context, stream, resource, 1, 1, 1,
                          {0}, {0}, {3.0}, one_page};
  extra_batch.reject_initial_capacity = false;
  extra_batch.report_extra_cursor_batch = true;
  LifetimeState extra_batch_lifetime{context};
  DenialState extra_batch_denied;
  {
    CurrentResourceDenial denial{extra_batch_denied};
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
      (void)execute_point_region_knn_average_top_k(
          request_for(extra_batch, one_key_table, 1), stream, resource,
          lifetime_ops(extra_batch_lifetime),
          {lease_quarantine, &extra_batch}, fake_ops(extra_batch),
          real_native_relational_ops());
    });
  }
  assert(extra_batch_denied.allocations == 0);
  expect_lifetime_retired(extra_batch_lifetime);
  assert(extra_batch.cancelled && extra_batch.cursor_released);
  assert(extra_batch.results_released == 1);
  assert(extra_batch.leases_released == 0);

  FakeSpatial invalid_order{context, stream, resource, 1, 1, 1,
                            {0}, {0}, {3.0}, one_page};
  invalid_order.reject_initial_capacity = false;
  invalid_order.report_refinement_above_bbox = true;
  LifetimeState invalid_order_lifetime{context};
  DenialState invalid_order_denied;
  {
    CurrentResourceDenial denial{invalid_order_denied};
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
      (void)execute_point_region_knn_average_top_k(
          request_for(invalid_order, one_key_table, 1), stream, resource,
          lifetime_ops(invalid_order_lifetime),
          {lease_quarantine, &invalid_order}, fake_ops(invalid_order),
          real_native_relational_ops());
    });
  }
  assert(invalid_order_denied.allocations == 0);
  expect_lifetime_retired(invalid_order_lifetime);
  assert(!invalid_order.cancelled && invalid_order.cursor_released);
  assert(invalid_order.results_released == 1);
  assert(invalid_order.leases_released == 1);
}

void failed_lease_release_is_quarantined_and_retryable(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  std::vector<std::uint64_t> queries{0};
  std::vector<std::uint64_t> targets{0};
  std::vector<double> distances{3.0};
  std::vector<Page> pages{{0, 1, 1, true}};
  FakeSpatial state{context, stream, resource, 1, 1, 1,
                    queries, targets, distances, pages};
  state.reject_initial_capacity = false;
  state.fail_lease_release_once = true;
  auto key = nullable_int64({42}, {}, stream, resource);
  ::cudf::table_view keys{{key->view()}};
  LifetimeState lifetime{context};
  DenialState denied;
  {
    CurrentResourceDenial denial{denied};
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
      (void)execute_point_region_knn_average_top_k(
          request_for(state, keys, 1), stream, resource,
          lifetime_ops(lifetime), {lease_quarantine, &state},
          fake_ops(state), real_native_relational_ops());
    });
  }
  assert(denied.allocations == 0);
  expect_lifetime_retired(lifetime);
  assert(state.cancelled && state.cursor_released);
  assert(state.results_released == 1);
  assert(state.leases_released == 1);
  assert(state.quarantined_leases == 1);
  assert(state.quarantined_lease ==
         reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&state));

  cugeo_geometry_cuda_diagnostic diagnostic{};
  diagnostic.struct_size = sizeof(diagnostic);
  assert(fake_lease_release(&state, state.quarantined_lease, &diagnostic) ==
         CUGEO_GEOMETRY_CUDA_SUCCESS);
  state.quarantined_lease = nullptr;
  assert(state.leases_released == 2);
}

void stable_cccl_average_compaction(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  std::array<double, 7> const host_counts{0.0, 2.0, -0.0, 1.0,
                                           0.0, 3.0, 0.0};
  std::array<double, 7> const host_sums{99.0, 10.0, 88.0, 9.0,
                                         77.0, 12.0, 66.0};
  rmm::device_buffer counts{sizeof(host_counts), stream, resource};
  rmm::device_buffer sums{sizeof(host_sums), stream, resource};
  rmm::device_buffer selected_groups{
      host_counts.size() * sizeof(std::int32_t), stream, resource};
  rmm::device_buffer averages{host_counts.size() * sizeof(double), stream,
                              resource};
  rmm::device_buffer selected_count{sizeof(std::uint64_t), stream, resource};
  rmm::device_buffer status{sizeof(std::uint32_t), stream, resource};
  runtime(cudaMemcpyAsync(counts.data(), host_counts.data(),
                          sizeof(host_counts), cudaMemcpyHostToDevice,
                          stream.get()));
  runtime(cudaMemcpyAsync(sums.data(), host_sums.data(), sizeof(host_sums),
                          cudaMemcpyHostToDevice, stream.get()));
  runtime(cudaMemsetAsync(status.data(), 0, status.size(), stream.get()));

  std::uint64_t scratch_bytes{};
  assert(cugeo_geometry_cudf_query_select_postgresql_float8_average_scratch(
             host_counts.size(), &scratch_bytes,
             reinterpret_cast<void*>(stream.get())) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(scratch_bytes != 0);
  rmm::device_buffer scratch{static_cast<std::size_t>(scratch_bytes), stream,
                             resource};
  assert(cugeo_geometry_cudf_launch_select_postgresql_float8_average_groups(
             static_cast<double const*>(counts.data()), host_counts.size(),
             static_cast<std::int32_t*>(selected_groups.data()),
             static_cast<std::uint64_t*>(selected_count.data()),
             scratch.data(), scratch_bytes - 1,
             reinterpret_cast<void*>(stream.get())) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  assert(cugeo_geometry_cudf_launch_select_postgresql_float8_average_groups(
             static_cast<double const*>(counts.data()), host_counts.size(),
             static_cast<std::int32_t*>(selected_groups.data()),
             static_cast<std::uint64_t*>(selected_count.data()),
             scratch.data(), scratch_bytes,
             reinterpret_cast<void*>(stream.get())) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  std::uint64_t compacted_rows{};
  runtime(cudaMemcpyAsync(&compacted_rows, selected_count.data(),
                          sizeof(compacted_rows), cudaMemcpyDeviceToHost,
                          stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  assert(compacted_rows == 3);
  assert(cugeo_geometry_cudf_launch_finalize_selected_postgresql_float8_average(
             static_cast<double const*>(counts.data()),
             static_cast<double const*>(sums.data()), host_counts.size(),
             static_cast<std::int32_t const*>(selected_groups.data()),
             compacted_rows, static_cast<double*>(averages.data()),
             static_cast<std::uint32_t*>(status.data()),
             reinterpret_cast<void*>(stream.get())) == CUGEO_GEOMETRY_CUDF_SUCCESS);

  std::array<std::int32_t, 3> actual_groups{};
  std::array<double, 3> actual_averages{};
  std::uint32_t actual_status{};
  runtime(cudaMemcpyAsync(actual_groups.data(), selected_groups.data(),
                          sizeof(actual_groups), cudaMemcpyDeviceToHost,
                          stream.get()));
  runtime(cudaMemcpyAsync(actual_averages.data(), averages.data(),
                          sizeof(actual_averages), cudaMemcpyDeviceToHost,
                          stream.get()));
  runtime(cudaMemcpyAsync(&actual_status, status.data(), sizeof(actual_status),
                          cudaMemcpyDeviceToHost, stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  assert((actual_groups == std::array<std::int32_t, 3>{1, 3, 5}));
  assert((actual_averages == std::array<double, 3>{5.0, 9.0, 4.0}));
  assert(actual_status == 0);

  // N != 0 is the selection predicate, so malformed nonzero states are not
  // silently filtered. They retain encounter order and finalization owns the
  // same invalid-state classification as the former fused kernel.
  std::array<double, 4> const invalid_counts{
      -1.0, std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(), 0.0};
  runtime(cudaMemcpyAsync(counts.data(), invalid_counts.data(),
                          sizeof(invalid_counts), cudaMemcpyHostToDevice,
                          stream.get()));
  runtime(cudaMemsetAsync(status.data(), 0, status.size(), stream.get()));
  assert(cugeo_geometry_cudf_launch_select_postgresql_float8_average_groups(
             static_cast<double const*>(counts.data()), invalid_counts.size(),
             static_cast<std::int32_t*>(selected_groups.data()),
             static_cast<std::uint64_t*>(selected_count.data()),
             scratch.data(), scratch_bytes,
             reinterpret_cast<void*>(stream.get())) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  runtime(cudaMemcpyAsync(&compacted_rows, selected_count.data(),
                          sizeof(compacted_rows), cudaMemcpyDeviceToHost,
                          stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  assert(compacted_rows == 3);
  assert(cugeo_geometry_cudf_launch_finalize_selected_postgresql_float8_average(
             static_cast<double const*>(counts.data()),
             static_cast<double const*>(sums.data()), invalid_counts.size(),
             static_cast<std::int32_t const*>(selected_groups.data()),
             compacted_rows, static_cast<double*>(averages.data()),
             static_cast<std::uint32_t*>(status.data()),
             reinterpret_cast<void*>(stream.get())) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  runtime(cudaMemcpyAsync(actual_groups.data(), selected_groups.data(),
                          sizeof(actual_groups), cudaMemcpyDeviceToHost,
                          stream.get()));
  runtime(cudaMemcpyAsync(&actual_status, status.data(), sizeof(actual_status),
                          cudaMemcpyDeviceToHost, stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  assert((actual_groups == std::array<std::int32_t, 3>{0, 1, 2}));
  assert(actual_status == 3);

  // The extent stays 64-bit at the C ABI and CUB call. The Int32 group-ID
  // representation admits its exact maximum and rejects the first value that
  // could produce an unrepresentable selected ID before launching work.
  assert(cugeo_geometry_cudf_query_select_postgresql_float8_average_scratch(
             static_cast<std::uint64_t>(
                 std::numeric_limits<std::int32_t>::max()),
             &scratch_bytes, reinterpret_cast<void*>(stream.get())) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(cugeo_geometry_cudf_query_select_postgresql_float8_average_scratch(
             static_cast<std::uint64_t>(
                 std::numeric_limits<std::int32_t>::max()) +
                 1,
             &scratch_bytes, reinterpret_cast<void*>(stream.get())) ==
         CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
}

void exact_postgresql_float8_semantics(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto const infinity = std::numeric_limits<double>::infinity();
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  auto const minimum_subnormal =
      std::bit_cast<double>(std::uint64_t{1});
  std::vector<double> const distances{
      nan,
      infinity, 7.0,
      9.0,
      -infinity, -infinity,
      infinity, -infinity,
      1.0e16, -1.0e16, 1.0,
      1.0e16, 1.0, -1.0e16,
      -0.0,
      minimum_subnormal, 0.0,
      infinity, 1.0e200, -1.0e200};
  std::vector<std::int64_t> const key_values{
      1,
      2, 2,
      3,
      4, 4,
      5, 5,
      6, 6, 6,
      7, 7, 7,
      8,
      9, 9,
      10, 10, 10};
  std::vector<std::uint64_t> queries(distances.size());
  std::vector<std::uint64_t> targets(distances.size(), 0);
  for (std::size_t row = 0; row < queries.size(); ++row) queries[row] = row;
  std::vector<Page> const fragmented_pages{
      {0, 4, 4, false}, {4, 3, 7, false}, {7, 5, 12, false},
      {12, 2, 14, false}, {14, 6, 20, true}};

  auto key = nullable_int64(key_values, {}, stream, resource);
  ::cudf::table_view keys{{key->view()}};
  FakeSpatial fragmented{context, stream, resource, distances.size(), 1, 1,
                         queries, targets, distances, fragmented_pages};
  fragmented.reject_initial_capacity = false;
  LifetimeState lifetime{context};
  DenialState denied;
  std::vector<std::int64_t> first_keys;
  std::vector<double> first_averages;
  {
    CurrentResourceDenial denial{denied};
    auto result = execute_point_region_knn_average_top_k(
        request_for(fragmented, keys, 20), stream, resource,
        lifetime_ops(lifetime), {lease_quarantine, &fragmented},
        fake_ops(fragmented), real_native_relational_ops());
    auto const view = result.view();
    assert(view.num_rows() == 10);
    first_keys = copy_int64(view.column(0), stream);
    first_averages = copy_double(view.column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
  }
  assert(denied.allocations == 0);
  expect_lifetime_retired(lifetime);
  assert((first_keys == std::vector<std::int64_t>{1, 5, 2, 10, 3,
                                                  6, 7, 8, 9, 4}));
  assert(std::isnan(first_averages[0]));
  assert(std::isnan(first_averages[1]));
  assert(first_averages[2] == infinity);
  assert(first_averages[3] == infinity);
  assert(first_averages[4] == 9.0);
  assert(std::bit_cast<std::uint64_t>(first_averages[5]) ==
         UINT64_C(0x3fd5555555555555));
  // Key 7 holds 1e16, 1, -1e16 (the ordered fold loses the 1); keys 8 and 9
  // average -0 and a half subnormal to +0 either way.
  assert(std::bit_cast<std::uint64_t>(first_averages[6]) ==
         (g_ordered_average ? 0 : UINT64_C(0x3fd5555555555555)));
  for (std::size_t row = 7; row <= 8; ++row) {
    assert(std::bit_cast<std::uint64_t>(first_averages[row]) == 0);
  }
  assert(first_averages[9] == -infinity);

  std::vector<Page> const alternate_pages{
      {0, 1, 1, false}, {1, 7, 8, false}, {8, 8, 16, false},
      {16, 4, 20, true}};
  FakeSpatial alternate{context, stream, resource, distances.size(), 1, 1,
                        queries, targets, distances, alternate_pages};
  alternate.reject_initial_capacity = false;
  LifetimeState alternate_lifetime{context};
  DenialState alternate_denied;
  {
    CurrentResourceDenial denial{alternate_denied};
    auto result = execute_point_region_knn_average_top_k(
        request_for(alternate, keys, 20), stream, resource,
        lifetime_ops(alternate_lifetime), {lease_quarantine, &alternate},
        fake_ops(alternate), real_native_relational_ops());
    auto const view = result.view();
    auto alternate_keys = copy_int64(view.column(0), stream);
    auto alternate_averages = copy_double(view.column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert(alternate_keys == first_keys);
    for (std::size_t row = 0; row < first_averages.size(); ++row) {
      if (std::isnan(first_averages[row])) {
        assert(std::isnan(alternate_averages[row]));
      } else {
        assert(std::bit_cast<std::uint64_t>(alternate_averages[row]) ==
               std::bit_cast<std::uint64_t>(first_averages[row]));
      }
    }
  }
  assert(alternate_denied.allocations == 0);
  expect_lifetime_retired(alternate_lifetime);

  std::vector<std::uint64_t> const overflow_queries{0, 1, 2};
  std::vector<std::uint64_t> const overflow_targets(3, 0);
  std::vector<double> const overflow_values{1.0e200, -1.0e200, infinity};
  // The first page records finite-input overflow in the persistent AVG state.
  // A later provider page must still pass its independent row-ID validation;
  // terminal classification remains PostgreSQL Float8 overflow, not malformed
  // provider row identity.
  std::vector<Page> const overflow_pages{{0, 2, 2, false},
                                         {2, 1, 3, true}};
  FakeSpatial overflow{context, stream, resource, 3, 1, 1,
                       overflow_queries, overflow_targets, overflow_values,
                       overflow_pages};
  overflow.reject_initial_capacity = false;
  auto overflow_key = nullable_int64({11, 11, 11}, {}, stream, resource);
  ::cudf::table_view overflow_keys{{overflow_key->view()}};
  LifetimeState overflow_lifetime{context};
  DenialState overflow_denied;
  {
    CurrentResourceDenial denial{overflow_denied};
    auto const run = [&] {
      return execute_point_region_knn_average_top_k(
          request_for(overflow, overflow_keys, 1), stream, resource,
          lifetime_ops(overflow_lifetime), {lease_quarantine, &overflow},
          fake_ops(overflow), real_native_relational_ops());
    };
    if (g_ordered_average) {
      expect_status(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, [&] { (void)run(); });
    } else {
      // TOLERANCE judges overflow on the exact total only (a deliberate
      // difference from PostgreSQL's Sxx check): +inf, no error.
      auto result = run();
      auto const averages = copy_double(result.view().column(1), stream);
      runtime(cudaStreamSynchronize(stream.get()));
      assert(averages.size() == 1 && averages[0] == infinity);
    }
  }
  assert(overflow_denied.allocations == 0);
  expect_lifetime_retired(overflow_lifetime);
  assert(!overflow.cancelled && overflow.cursor_released);
  assert(overflow.results_released == 2 && overflow.leases_released == 2);

  // Finite values whose exact sum rounds past DBL_MAX: both AVG modes raise
  // PostgreSQL's 22003 as CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, the value-domain status
  // a caller never retries as resource exhaustion.
  std::vector<double> const finite_values(3, 1.0e308);
  std::vector<Page> const finite_pages{{0, 3, 3, true}};
  FakeSpatial finite{context, stream, resource, 3, 1, 1,
                     overflow_queries, overflow_targets, finite_values,
                     finite_pages};
  finite.reject_initial_capacity = false;
  LifetimeState finite_lifetime{context};
  DenialState finite_denied;
  {
    CurrentResourceDenial denial{finite_denied};
    auto raised = false;
    try {
      (void)execute_point_region_knn_average_top_k(
          request_for(finite, overflow_keys, 1), stream, resource,
          lifetime_ops(finite_lifetime), {lease_quarantine, &finite},
          fake_ops(finite), real_native_relational_ops());
    } catch (StatusError const& error) {
      raised = error.status() == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE &&
               std::string_view{error.what()} == "value out of range: overflow";
    }
    assert(raised);
  }
  assert(finite_denied.allocations == 0);
  expect_lifetime_retired(finite_lifetime);
  assert(!finite.cancelled && finite.cursor_released);

  // TOLERANCE AVG of a group past the exact Float8 value bound (lowered to
  // two through its test seam): CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, PostgreSQL
  // answers.
  if (!g_ordered_average) {
    std::vector<double> const three{1.0, 2.0, 3.0};
    FakeSpatial bounded{context, stream, resource, 3, 1, 1,
                        overflow_queries, overflow_targets, three, finite_pages};
    bounded.reject_initial_capacity = false;
    LifetimeState bounded_lifetime{context};
    DenialState bounded_denied;
    cugeo::geometry::cudf::detail::stage::set_exact_float8_max_values(2);
    {
      CurrentResourceDenial denial{bounded_denied};
      auto raised = false;
      try {
        (void)execute_point_region_knn_average_top_k(
            request_for(bounded, overflow_keys, 1), stream, resource,
            lifetime_ops(bounded_lifetime), {lease_quarantine, &bounded},
            fake_ops(bounded), real_native_relational_ops());
      } catch (StatusError const& error) {
        raised = error.status() == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED &&
                 std::string_view{error.what()} ==
                     "Float8 SUM/AVG group exceeds 2^42 values";
      }
      assert(raised);
    }
    cugeo::geometry::cudf::detail::stage::set_exact_float8_max_values(0);
    assert(bounded_denied.allocations == 0);
    expect_lifetime_retired(bounded_lifetime);
    assert(!bounded.cancelled && bounded.cursor_released);
  }
}

}
