// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_point_region_knn_average_top_k_fake.hpp"

namespace knn_average_top_k_test {

void seed_threshold_follows_permuted_group_labels(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  std::vector<std::uint64_t> const seed_rows{0, 3};
  auto const evaluate = [&](std::vector<std::int32_t> const& labels,
                            std::vector<double> const& counts,
                            std::vector<double> const& sums,
                            std::vector<std::int32_t> const& expected_groups) {
    assert(labels.size() == counts.size() && counts.size() == sums.size());
    rmm::device_buffer device_seed_rows{seed_rows.size() * sizeof(seed_rows[0]),
                                        stream, resource};
    rmm::device_buffer device_labels{labels.size() * sizeof(labels[0]), stream,
                                     resource};
    rmm::device_buffer device_counts{counts.size() * sizeof(counts[0]), stream,
                                     resource};
    rmm::device_buffer device_sums{sums.size() * sizeof(sums[0]), stream,
                                   resource};
    rmm::device_buffer device_groups{
        seed_rows.size() * sizeof(std::int32_t), stream, resource};
    rmm::device_buffer device_averages{seed_rows.size() * sizeof(double),
                                       stream, resource};
    rmm::device_buffer status{sizeof(std::uint32_t), stream, resource};
    runtime(cudaMemcpyAsync(device_seed_rows.data(), seed_rows.data(),
                            device_seed_rows.size(), cudaMemcpyHostToDevice,
                            stream.get()));
    runtime(cudaMemcpyAsync(device_labels.data(), labels.data(),
                            device_labels.size(), cudaMemcpyHostToDevice,
                            stream.get()));
    runtime(cudaMemcpyAsync(device_counts.data(), counts.data(),
                            device_counts.size(), cudaMemcpyHostToDevice,
                            stream.get()));
    runtime(cudaMemcpyAsync(device_sums.data(), sums.data(),
                            device_sums.size(), cudaMemcpyHostToDevice,
                            stream.get()));
    runtime(cudaMemsetAsync(status.data(), 0, status.size(), stream.get()));
    assert(cugeo_geometry_cudf_launch_gather_knn_seed_groups(
               static_cast<std::uint64_t const*>(device_seed_rows.data()),
               seed_rows.size(),
               static_cast<std::int32_t const*>(device_labels.data()),
               labels.size(), labels.size(),
               static_cast<std::int32_t*>(device_groups.data()),
               static_cast<std::uint32_t*>(status.data()),
               reinterpret_cast<void*>(stream.get())) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(cugeo_geometry_cudf_launch_finalize_selected_postgresql_float8_average(
               static_cast<double const*>(device_counts.data()),
               static_cast<double const*>(device_sums.data()), counts.size(),
               static_cast<std::int32_t const*>(device_groups.data()),
               seed_rows.size(),
               static_cast<double*>(device_averages.data()),
               static_cast<std::uint32_t*>(status.data()),
               reinterpret_cast<void*>(stream.get())) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    std::vector<std::int32_t> groups(seed_rows.size());
    std::vector<double> averages(seed_rows.size());
    std::uint32_t host_status{};
    runtime(cudaMemcpyAsync(groups.data(), device_groups.data(),
                            device_groups.size(), cudaMemcpyDeviceToHost,
                            stream.get()));
    runtime(cudaMemcpyAsync(averages.data(), device_averages.data(),
                            device_averages.size(), cudaMemcpyDeviceToHost,
                            stream.get()));
    runtime(cudaMemcpyAsync(&host_status, status.data(), sizeof(host_status),
                            cudaMemcpyDeviceToHost, stream.get()));
    runtime(cudaStreamSynchronize(stream.get()));
    assert(host_status == 0 && groups == expected_groups);
    assert((averages == std::vector<double>{100.0, 90.0}));
    assert(*std::min_element(averages.begin(), averages.end()) == 90.0);
  };

  evaluate({0, 1, 2, 3}, {1.0, 1.0, 1.0, 1.0},
           {100.0, 20.0, 30.0, 90.0}, {0, 3});
  evaluate({2, 0, 3, 1}, {1.0, 1.0, 1.0, 1.0},
           {20.0, 90.0, 100.0, 30.0}, {2, 1});
}

void automatic_branch_bound_composition(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto key = nullable_int64({10, 20, 30, 40, 50, 60}, {}, stream, resource);
  ::cudf::table_view keys{{key->view()}};
  // LIMIT 1 seeds the four rows with the highest certificates (rows 0-3).
  // Their exact AVGs set the threshold to the largest, 97. Row 4's
  // certificate equals it and survives; row 5's is below it and is pruned.
  FakeSpatial used{context, stream, resource, 6, 1, 1,
                   {0, 1, 2, 3, 4}, {0, 0, 0, 0, 0},
                   {50.0, 97.0, 40.0, 30.0, 98.0}, {}};
  used.reject_initial_capacity = false;
  used.selected_runs = {
      {{0, 1, 2, 3}, {{0, 4, 4, true}}},
      {{4}, {{4, 1, 1, true}}},
  };
  used.enable_upper({101.0, 100.0, 99.0, 98.0, 97.0, 60.0},
                    {{0, 2, 2, false}, {2, 2, 4, false},
                     {4, 2, 6, true}});
  LifetimeState used_lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(used, keys, 1), stream, resource,
        lifetime_ops(used_lifetime), {lease_quarantine, &used},
        fake_ops(used), real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    auto const averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{50}));
    assert((averages == std::vector<double>{98.0}));
    auto const& telemetry = result.telemetry();
    assert(telemetry.branch_bound_admitted == 1);
    assert(telemetry.branch_bound_used == 1);
    // One retained certificate pass serves both seed choice and survivors.
    assert(telemetry.certificate_passes == 1);
    assert(telemetry.certificate_rows == 6);
    assert(telemetry.certificate_pages == 3);
    assert(telemetry.seed_rows == 4 && telemetry.survivor_rows == 1 &&
           telemetry.pruned_rows == 1);
    assert(telemetry.threshold_equal_rows == 1);
    assert(telemetry.pruning_threshold == 97.0);
    assert(telemetry.exact_query_rows == 5);
    assert(telemetry.index_reuse_count == 3);
    assert(telemetry.provider.query_count == 5);
    assert(telemetry.provider.index_reuse_count == 3);
    assert(telemetry.certificate_provider.query_count == 6);
    assert(telemetry.certificate_provider.index_reuse_count == 1);
  }
  expect_lifetime_retired(used_lifetime);
  assert(used.upper_cursor_creations == 1 &&
         used.upper_cursor_releases == 1 &&
         used.upper_cursor_cancellations == 0);
  assert(used.cursor_creations == 2 && used.selected_cursor_creations == 2 &&
         used.cursor_releases == 2 && used.cursor_cancellations == 0);
  assert(used.index_reuses == 3);

  // A streamed chunk carries the AVG of the limit-th winner of earlier chunks
  // as a pruning floor. It raises the seed threshold (95) to 97: the row whose
  // certificate equals the floor survives, the row certified at 96 (which
  // the seed threshold alone keeps) is pruned, and the TopK is unchanged.
  FakeSpatial floored{context, stream, resource, 6, 1, 1,
                      {0, 1, 2, 3, 4}, {0, 0, 0, 0, 0},
                      {50.0, 95.0, 40.0, 30.0, 98.0}, {}};
  floored.reject_initial_capacity = false;
  floored.selected_runs = {
      {{0, 1, 2, 3}, {{0, 4, 4, true}}},
      {{4}, {{4, 1, 1, true}}},
  };
  floored.enable_upper({101.0, 100.0, 99.0, 98.0, 97.0, 96.0},
                       {{0, 2, 2, false}, {2, 2, 4, false},
                        {4, 2, 6, true}});
  LifetimeState floored_lifetime{context};
  {
    auto request = request_for(floored, keys, 1);
    request.pruning_floor = 97.0;
    auto result = execute_point_region_knn_average_top_k(
        request, stream, resource, lifetime_ops(floored_lifetime),
        {lease_quarantine, &floored}, fake_ops(floored),
        real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    auto const averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{50}));
    assert((averages == std::vector<double>{98.0}));
    auto const& telemetry = result.telemetry();
    assert(telemetry.branch_bound_used == 1);
    assert(telemetry.pruning_threshold == 97.0);
    assert(telemetry.seed_rows == 4 && telemetry.survivor_rows == 1 &&
           telemetry.pruned_rows == 1);
    assert(telemetry.threshold_equal_rows == 1);
    assert(telemetry.exact_query_rows == 5);
  }
  expect_lifetime_retired(floored_lifetime);

  // Prove that pruning changes only the exact-work cardinality: the same
  // request through the untouched exhaustive path produces bit-identical
  // ordered keys and averages.
  FakeSpatial exhaustive{context,
                         stream,
                         resource,
                         6,
                         1,
                         1,
                         {0, 1, 2, 3, 4, 5},
                         {0, 0, 0, 0, 0, 0},
                         {50.0, 97.0, 40.0, 30.0, 98.0, 60.0},
                         {{0, 3, 3, false}, {3, 3, 6, true}}};
  exhaustive.reject_initial_capacity = false;
  LifetimeState exhaustive_lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(exhaustive, keys, 1), stream, resource,
        lifetime_ops(exhaustive_lifetime), {lease_quarantine, &exhaustive},
        fake_ops(exhaustive), real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    auto const averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{50}));
    assert((averages == std::vector<double>{98.0}));
    assert(result.telemetry().branch_bound_admitted == 0);
    assert(result.telemetry().exact_query_rows == 6);
  }
  expect_lifetime_retired(exhaustive_lifetime);

  // Every certificate below the seeds' threshold (100): no survivor cursor.
  FakeSpatial no_survivor{context, stream, resource, 6, 1, 1,
                          {0, 1, 2, 3}, {0, 0, 0, 0},
                          {100.0, 90.0, 85.0, 84.0}, {}};
  no_survivor.reject_initial_capacity = false;
  no_survivor.selected_runs = {{{0, 1, 2, 3}, {{0, 4, 4, true}}}};
  no_survivor.enable_upper({101.0, 100.0, 99.0, 98.0, 80.0, 70.0},
                           {{0, 3, 3, false}, {3, 3, 6, true}});
  LifetimeState no_survivor_lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(no_survivor, keys, 1), stream, resource,
        lifetime_ops(no_survivor_lifetime),
        {lease_quarantine, &no_survivor}, fake_ops(no_survivor),
        real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{10}));
    auto const& telemetry = result.telemetry();
    assert(telemetry.branch_bound_used == 1);
    assert(telemetry.seed_rows == 4 && telemetry.survivor_rows == 0 &&
           telemetry.pruned_rows == 2 && telemetry.exact_query_rows == 4);
    assert(telemetry.index_reuse_count == 2);
    // Exact-provider telemetry remains provider-authenticated at the seed
    // drain's reuse count; total shared-index reuse is the top-level value.
    assert(telemetry.provider.index_reuse_count == 2);
    assert(telemetry.certificate_provider.index_reuse_count == 1);
  }
  expect_lifetime_retired(no_survivor_lifetime);
  assert(no_survivor.cursor_creations == 1 &&
         no_survivor.upper_cursor_creations == 1 &&
         no_survivor.index_reuses == 2);

  for (bool nullable_duplicate : {false, true}) {
    auto duplicate_key = nullable_int64(
        {7, 7, 9}, nullable_duplicate ? std::vector<std::size_t>{0, 1}
                                       : std::vector<std::size_t>{},
        stream, resource);
    ::cudf::table_view duplicate_keys{{duplicate_key->view()}};
    // Two groups, both seeds: one selected pass evaluates all three rows.
    FakeSpatial duplicate{context, stream, resource, 3, 1, 1,
                          {0, 1, 2}, {0, 0, 0}, {3.0, 2.0, 1.0}, {}};
    duplicate.reject_initial_capacity = false;
    duplicate.selected_runs = {{{0, 1, 2}, {{0, 3, 3, true}}}};
    duplicate.enable_upper({4.0, 3.0, 2.0}, {{0, 3, 3, true}});
    LifetimeState duplicate_lifetime{context};
    {
      auto result = execute_point_region_knn_average_top_k(
          request_for(duplicate, duplicate_keys, 1), stream, resource,
          lifetime_ops(duplicate_lifetime), {lease_quarantine, &duplicate},
          fake_ops(duplicate), real_native_relational_ops());
      auto const averages = copy_double(result.view().column(1), stream);
      runtime(cudaStreamSynchronize(stream.get()));
      assert((averages == std::vector<double>{2.5}));
      assert(result.telemetry().branch_bound_used == 1);
      assert(result.telemetry().certificate_passes == 1);
      assert(result.telemetry().seed_rows == 3);
      assert(result.telemetry().exact_query_rows == 3);
      assert(result.telemetry().index_reuse_count == 2);
    }
    expect_lifetime_retired(duplicate_lifetime);
    assert(duplicate.upper_cursor_creations == 1 &&
           duplicate.cursor_creations == 1 && duplicate.index_reuses == 2);
  }

  FakeSpatial other_provider{context, stream, resource, 3, 1, 1,
                             {0, 1, 2}, {0, 0, 0}, {3.0, 2.0, 1.0},
                             {{0, 3, 3, true}}};
  other_provider.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_OXIDE;
  other_provider.reject_initial_capacity = false;
  other_provider.enable_upper({4.0, 3.0, 2.0}, {{0, 3, 3, true}});
  auto other_key = nullable_int64({1, 2, 3}, {}, stream, resource);
  ::cudf::table_view other_keys{{other_key->view()}};
  LifetimeState other_lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(other_provider, other_keys, 1), stream, resource,
        lifetime_ops(other_lifetime), {lease_quarantine, &other_provider},
        fake_ops(other_provider), real_native_relational_ops());
    assert(result.telemetry().branch_bound_admitted == 0);
    assert(result.telemetry().index_reuse_count == 1);
  }
  expect_lifetime_retired(other_lifetime);
  assert(other_provider.upper_cursor_creations == 0 &&
         other_provider.cursor_creations == 1);

  FakeSpatial missing_selected{context, stream, resource, 3, 1, 1,
                               {0, 1, 2}, {0, 0, 0}, {3.0, 2.0, 1.0},
                               {{0, 3, 3, true}}};
  missing_selected.reject_initial_capacity = false;
  missing_selected.enable_upper({4.0, 3.0, 2.0}, {{0, 3, 3, true}});
  auto missing_key = nullable_int64({1, 2, 3}, {}, stream, resource);
  ::cudf::table_view missing_keys{{missing_key->view()}};
  LifetimeState missing_lifetime{context};
  {
    auto incomplete_ops = fake_ops(missing_selected);
    incomplete_ops.cursor_create_selected_device = nullptr;
    auto result = execute_point_region_knn_average_top_k(
        request_for(missing_selected, missing_keys, 1), stream, resource,
        lifetime_ops(missing_lifetime), {lease_quarantine, &missing_selected},
        incomplete_ops, real_native_relational_ops());
    assert(result.telemetry().branch_bound_admitted == 0);
    assert(result.telemetry().exact_query_rows == 3);
    assert(result.telemetry().index_reuse_count == 1);
  }
  expect_lifetime_retired(missing_lifetime);
  assert(missing_selected.upper_cursor_creations == 0 &&
         missing_selected.cursor_creations == 1);

  FakeSpatial upper_retry{context, stream, resource, 4, 1, 1,
                          {0, 1, 2, 3}, {0, 0, 0, 0},
                          {100.0, 90.0, 80.0, 70.0}, {}};
  upper_retry.reject_initial_capacity = false;
  // Four rows at LIMIT 2 are all seeds.
  upper_retry.selected_runs = {{{0, 1, 2, 3}, {{0, 4, 4, true}}}};
  // The pass first asks for the admitted four-row page, which is rejected
  // retryably; the halved two-row pages then complete it.
  upper_retry.enable_upper({101.0, 100.0, 80.0, 70.0},
                           {{0, 2, 2, false}, {2, 2, 4, true}});
  upper_retry.upper_reject_initial_capacity = true;
  upper_retry.upper_capacity_gate = 3;
  upper_retry.upper_initial_submissions = 5;
  auto upper_retry_key = nullable_int64({1, 2, 3, 4}, {}, stream, resource);
  ::cudf::table_view upper_retry_keys{{upper_retry_key->view()}};
  LifetimeState upper_retry_lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(upper_retry, upper_retry_keys, 2), stream, resource,
        lifetime_ops(upper_retry_lifetime), {lease_quarantine, &upper_retry},
        fake_ops(upper_retry), real_native_relational_ops());
    assert(result.telemetry().branch_bound_used == 1);
    assert(result.telemetry().certificate_passes == 1 &&
           result.telemetry().certificate_rows == 4 &&
           result.telemetry().certificate_pages == 2);
  }
  expect_lifetime_retired(upper_retry_lifetime);
  assert(upper_retry.upper_cursor_creations == 1 &&
         upper_retry.upper_cursor_releases == 1 &&
         upper_retry.upper_cursor_cancellations == 0 &&
         upper_retry.cursor_creations == 1);

  FakeSpatial hostile_upper_retry{context, stream, resource, 2, 1, 1,
                                  {0, 1}, {0, 0}, {2.0, 1.0},
                                  {{0, 2, 2, true}}};
  hostile_upper_retry.reject_initial_capacity = false;
  hostile_upper_retry.enable_upper({3.0, 2.0}, {{0, 2, 2, true}});
  hostile_upper_retry.upper_reject_initial_capacity = true;
  hostile_upper_retry.upper_capacity_gate = 1;
  hostile_upper_retry.upper_mutate_capacity_progress = true;
  auto hostile_upper_key = nullable_int64({1, 2}, {}, stream, resource);
  ::cudf::table_view hostile_upper_keys{{hostile_upper_key->view()}};
  LifetimeState hostile_upper_lifetime{context};
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)execute_point_region_knn_average_top_k(
        request_for(hostile_upper_retry, hostile_upper_keys, 1), stream,
        resource, lifetime_ops(hostile_upper_lifetime),
        {lease_quarantine, &hostile_upper_retry}, fake_ops(hostile_upper_retry),
        real_native_relational_ops());
  });
  expect_lifetime_retired(hostile_upper_lifetime);
  assert(hostile_upper_retry.upper_cursor_creations == 1 &&
         hostile_upper_retry.upper_cursor_releases == 1 &&
         hostile_upper_retry.upper_cursor_cancellations == 1 &&
         hostile_upper_retry.cursor_creations == 0);
}

// Integer keys decide whether every SQL group is one query row by sorting;
// one NULL is still its own group; other key tables (FLOAT64, where -0 and
// +0 are one group and so are all NaNs; strings; several columns with NULLs)
// are grouped by hashing. Either way the branch-and-bound runs, over rows or
// over groups. Rows 1 and 2 share the group of every non-injective table.
void injective_keys_decide_branch_bound(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto run = [&](::cudf::table_view const& keys, bool injective) {
    FakeSpatial fake{context, stream, resource, 4, 1, 1,
                     {0, 1, 2, 3}, {0, 0, 0, 0},
                     {100.0, 90.0, 80.0, 70.0}, {}};
    fake.reject_initial_capacity = false;
    fake.selected_runs = {{{0, 1, 2, 3}, {{0, 4, 4, true}}}};
    fake.enable_upper({101.0, 100.0, 80.0, 70.0},
                      {{0, 4, 4, true}});
    LifetimeState lifetime{context};
    {
      auto result = execute_point_region_knn_average_top_k(
          request_for(fake, keys, 2), stream, resource,
          lifetime_ops(lifetime), {lease_quarantine, &fake}, fake_ops(fake),
          real_native_relational_ops());
      auto const averages =
          copy_double(result.view().column(keys.num_columns()), stream);
      runtime(cudaStreamSynchronize(stream.get()));
      assert(result.telemetry().branch_bound_admitted == 1);
      assert(result.telemetry().branch_bound_used == 1);
      assert((averages == (injective ? std::vector<double>{100.0, 90.0}
                                     : std::vector<double>{100.0, 85.0})));
    }
    expect_lifetime_retired(lifetime);
  };
  auto one_null = nullable_int64({4, 3, 2, 1}, {2}, stream, resource);
  run(::cudf::table_view{{one_null->view()}}, true);
  auto unique_float = float64_column({1.5, -0.0, 2.5, 3.5}, stream, resource);
  run(::cudf::table_view{{unique_float->view()}}, true);
  auto signed_zeros = float64_column({1.5, -0.0, 0.0, 3.5}, stream, resource);
  run(::cudf::table_view{{signed_zeros->view()}}, false);
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  auto nans = float64_column({1.5, nan, -nan, 3.5}, stream, resource);
  run(::cudf::table_view{{nans->view()}}, false);
  auto words = strings_column({"a", "bb", "bb", "b"}, stream, resource);
  run(::cudf::table_view{{words->view()}}, false);
  auto cased = strings_column({"a", "bb", "bB", "b"}, stream, resource);
  run(::cudf::table_view{{cased->view()}}, true);
  auto nulls = nullable_int64({7, 0, 0, 7}, {1, 2}, stream, resource);
  auto tags = strings_column({"x", "y", "y", "z"}, stream, resource);
  auto nan_tags = float64_column({nan, nan, nan, nan}, stream, resource);
  run(::cudf::table_view{{nulls->view(), tags->view(), nan_tags->view()}},
      false);
  auto split = strings_column({"x", "y", "w", "z"}, stream, resource);
  run(::cudf::table_view{{nulls->view(), split->view(), nan_tags->view()}},
      true);
}

// Groups of several rows rank by a group certificate, seed and prune as
// units, and every exact pass evaluates all rows of its groups. Keys 10
// (rows 0, 6) and 14 (rows 4, 7) repeat. LIMIT 1 seeds the four best groups
// (10, 11, 12, 13: rows 0-3 and 6); their best exact AVG, 95 (key 10), is
// the threshold. Group 14 survives on its rows' mean certificate (95.5), so
// both its rows are evaluated; group 15 is pruned.
void group_branch_bound_evaluates_whole_groups(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto key = nullable_int64({10, 11, 12, 13, 14, 15, 10, 14}, {}, stream,
                            resource);
  ::cudf::table_view keys{{key->view()}};
  FakeSpatial fake{context, stream, resource, 8, 1, 1,
                   {0, 1, 2, 3, 6, 4, 7}, {0, 0, 0, 0, 0, 0, 0},
                   {40.0, 90.0, 85.0, 80.0, 150.0, 94.0, 7.0}, {}};
  fake.reject_initial_capacity = false;
  fake.selected_runs = {
      {{0, 1, 2, 3, 6}, {{0, 5, 5, true}}},
      {{4, 7}, {{5, 2, 2, true}}},
  };
  fake.enable_upper({50.0, 100.0, 99.0, 98.0, 96.0, 9.0, 200.0, 95.0},
                    {{0, 8, 8, true}});
  LifetimeState lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(fake, keys, 1), stream, resource, lifetime_ops(lifetime),
        {lease_quarantine, &fake}, fake_ops(fake),
        real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    auto const averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{10}));
    assert((averages == std::vector<double>{95.0}));
    auto const& telemetry = result.telemetry();
    assert(telemetry.branch_bound_used == 1);
    assert(telemetry.seed_rows == 5 && telemetry.survivor_rows == 2 &&
           telemetry.pruned_rows == 1);
    assert(telemetry.pruning_threshold == 95.0);
    assert(telemetry.exact_query_rows == 7);
    assert(telemetry.index_reuse_count == 3);
  }
  expect_lifetime_retired(lifetime);
  assert(fake.upper_cursor_creations == 1 && fake.selected_cursor_creations == 2);
}

// A wide AVG group is bounded by the directed-up mean of its rows'
// certificates when that is below their largest. Each row has k = 1 pair.
// Group 14 (rows 4-6: UPPER 150, 10, 20) and the NULL-key group (rows 7, 8:
// 140, 30) would survive on their largest certificate, but their means (60,
// 85) are below the seeds' threshold, 90 (key 11), so both are pruned.
// Group 16 holds an unproved row (row 10), so its mean is unproved and it
// ranks first among the seeds. Group 17's mean is the threshold exactly
// (100, 80), and the group widening keeps it a survivor.
void wide_groups_prune_on_mean_certificates(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto key = nullable_int64({10, 11, 12, 13, 14, 14, 14, 0, 0, 16, 16, 17, 17},
                            {7, 8}, stream, resource);
  ::cudf::table_view keys{{key->view()}};
  FakeSpatial fake{context, stream, resource, 13, 1, 1,
                   {1, 2, 3, 9, 10, 11, 12}, {0, 0, 0, 0, 0, 0, 0},
                   {90.0, 85.0, 80.0, 50.0, 1.0, 30.0, 20.0}, {}};
  fake.reject_initial_capacity = false;
  fake.selected_runs = {
      {{1, 2, 3, 9, 10}, {{0, 5, 5, true}}},
      {{11, 12}, {{5, 2, 2, true}}},
  };
  auto const unproved = std::numeric_limits<double>::infinity();
  fake.enable_upper({50.0, 100.0, 99.0, 98.0, 150.0, 10.0, 20.0, 140.0, 30.0,
                     160.0, unproved, 100.0, 80.0},
                    {{0, 13, 13, true}});
  LifetimeState lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(fake, keys, 1), stream, resource, lifetime_ops(lifetime),
        {lease_quarantine, &fake}, fake_ops(fake),
        real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    auto const averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{11}));
    assert((averages == std::vector<double>{90.0}));
    auto const& telemetry = result.telemetry();
    assert(telemetry.branch_bound_used == 1);
    assert(telemetry.pruning_threshold == 90.0);
    assert(telemetry.seed_rows == 5 && telemetry.survivor_rows == 2 &&
           telemetry.pruned_rows == 6);
    assert(telemetry.groups == 8 && telemetry.pruned_groups == 3);
    assert(telemetry.threshold_equal_rows == 0);
    assert(telemetry.exact_query_rows == 7);
  }
  expect_lifetime_retired(lifetime);
  assert(fake.upper_cursor_creations == 1 && fake.selected_cursor_creations == 2);
}

// MAX prunes on MAX certificates. Key 10 repeats (rows 0, 6). LIMIT 1 seeds
// the four best groups (10-13); their best exact MAX, 45, is the threshold.
// Group 14 survives on its certificate (60) and loses (44); groups 15 and 16
// are pruned.
void maximum_prunes_on_maximum_certificates(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto key = nullable_int64({10, 11, 12, 13, 14, 15, 10, 16}, {}, stream,
                            resource);
  ::cudf::table_view keys{{key->view()}};
  FakeSpatial fake{context, stream, resource, 8, 1, 1,
                   {0, 1, 2, 3, 6, 4}, {0, 0, 0, 0, 0, 0},
                   {40.0, 30.0, 20.0, 10.0, 45.0, 44.0}, {}};
  fake.reject_initial_capacity = false;
  fake.upper_aggregate = CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX;
  fake.selected_runs = {
      {{0, 1, 2, 3, 6}, {{0, 5, 5, true}}},
      {{4}, {{5, 1, 1, true}}},
  };
  fake.enable_upper({50.0, 200.0, 200.0, 200.0, 60.0, 9.0, 200.0, 8.0},
                    {{0, 8, 8, true}});
  auto request = request_for(fake, keys, 1);
  request.aggregate = PointRegionKnnAggregate::maximum;
  LifetimeState lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request, stream, resource, lifetime_ops(lifetime),
        {lease_quarantine, &fake}, fake_ops(fake),
        real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    auto const maxima = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{10}));
    assert((maxima == std::vector<double>{45.0}));
    auto const& telemetry = result.telemetry();
    assert(telemetry.branch_bound_used == 1);
    assert(telemetry.seed_rows == 5 && telemetry.survivor_rows == 1 &&
           telemetry.pruned_rows == 2);
    assert(telemetry.pruning_threshold == 45.0);
  }
  expect_lifetime_retired(lifetime);
  assert(fake.upper_cursor_creations == 1 && fake.selected_cursor_creations == 2);
}

void automatic_branch_capacity_reset_and_failures(
    CUcontext context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  auto key = nullable_int64({0, 1, 2, 3, 4, 5}, {}, stream, resource);
  ::cudf::table_view keys{{key->view()}};
  // More survivors than one exact page (2 > 1) still take the selected
  // cursor; the retained certificates bound survivor selection, not the
  // exact page capacity. LIMIT 1 seeds rows 0-3; rows 4 and 5 are certified
  // above the seeds' threshold (100) and survive.
  FakeSpatial capacity{context, stream, resource, 6, 1, 1,
                       {0, 1, 2, 3, 4, 5},
                       {0, 0, 0, 0, 0, 0},
                       {100.0, 95.0, 90.0, 85.0, 80.0, 75.0},
                       {}};
  capacity.reject_initial_capacity = false;
  capacity.selected_runs = {
      {{0, 1, 2, 3},
       {{0, 1, 1, false}, {1, 1, 2, false}, {2, 1, 3, false},
        {3, 1, 4, true}}},
      {{4, 5}, {{4, 1, 1, false}, {5, 1, 2, true}}},
  };
  capacity.enable_upper({106.0, 105.0, 104.0, 103.0, 102.0, 101.0},
                        {{0, 2, 2, false}, {2, 2, 4, false},
                         {4, 2, 6, true}});
  auto capacity_request = request_for(capacity, keys, 1);
  capacity_request.page_capacity = 1;
  LifetimeState capacity_lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        capacity_request, stream, resource, lifetime_ops(capacity_lifetime),
        {lease_quarantine, &capacity}, fake_ops(capacity),
        real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    auto const averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{0}));
    assert((averages == std::vector<double>{100.0}));
    auto const& telemetry = result.telemetry();
    assert(telemetry.branch_bound_admitted == 1 &&
           telemetry.branch_bound_used == 1);
    assert(telemetry.certificate_passes == 1 &&
           telemetry.certificate_rows == 6);
    assert(telemetry.seed_rows == 4 && telemetry.survivor_rows == 2 &&
           telemetry.pruned_rows == 0);
    assert(telemetry.discarded_exact_query_rows == 0);
    assert(telemetry.exact_query_rows == 6);
    assert(telemetry.neighbor_occurrences == 6 && telemetry.pages == 6 &&
           telemetry.checked_gather_rows == 6);
    assert(telemetry.provider.query_count == 6 &&
           telemetry.provider.index_reuse_count == 3);
    assert(telemetry.index_reuse_count == 3);
  }
  expect_lifetime_retired(capacity_lifetime);
  assert(capacity.index_reuses == 3 && capacity.cursor_creations == 2 &&
         capacity.selected_cursor_creations == 2 &&
         capacity.upper_cursor_creations == 1);

  FakeSpatial unavailable{context, stream, resource, 3, 1, 1,
                          {0, 1, 2}, {0, 0, 0}, {100.0, 90.0, 80.0},
                          {{0, 3, 3, true}}};
  unavailable.reject_initial_capacity = false;
  // Three rows at LIMIT 1 are all seeds. The selected seed cursor completes
  // them with an empty terminal page, so no exact AVG exists. The distances
  // above are consumed only by the subsequent exhaustive cursor after the
  // GroupState reset.
  unavailable.selected_runs = {{{0, 1, 2}, {{0, 0, 3, true}}}};
  unavailable.enable_upper({101.0, 91.0, 81.0}, {{0, 3, 3, true}});
  auto unavailable_key = nullable_int64({10, 20, 30}, {}, stream, resource);
  ::cudf::table_view unavailable_keys{{unavailable_key->view()}};
  LifetimeState unavailable_lifetime{context};
  {
    auto result = execute_point_region_knn_average_top_k(
        request_for(unavailable, unavailable_keys, 1), stream, resource,
        lifetime_ops(unavailable_lifetime), {lease_quarantine, &unavailable},
        fake_ops(unavailable), real_native_relational_ops());
    auto const result_keys = copy_int64(result.view().column(0), stream);
    auto const averages = copy_double(result.view().column(1), stream);
    runtime(cudaStreamSynchronize(stream.get()));
    assert((result_keys == std::vector<std::int64_t>{10}));
    assert((averages == std::vector<double>{100.0}));
    auto const& telemetry = result.telemetry();
    assert(telemetry.branch_bound_admitted == 1 &&
           telemetry.branch_bound_used == 0);
    assert(telemetry.certificate_passes == 1 &&
           telemetry.certificate_rows == 3);
    assert(telemetry.seed_rows == 3 && telemetry.survivor_rows == 0 &&
           telemetry.pruned_rows == 0);
    assert(telemetry.exact_query_rows == 6 &&
           telemetry.discarded_exact_query_rows == 3);
    assert(telemetry.pages == 2 && telemetry.empty_terminal_pages == 1 &&
           telemetry.nonempty_pages == 1 &&
           telemetry.neighbor_occurrences == 3 &&
           telemetry.checked_gather_rows == 3);
    assert(telemetry.provider.query_count == 6 &&
           telemetry.provider.completed_query_rows == 6 &&
           telemetry.provider.index_reuse_count == 3);
    assert(telemetry.index_reuse_count == 3);
  }
  expect_lifetime_retired(unavailable_lifetime);
  assert(unavailable.index_reuses == 3 &&
         unavailable.cursor_creations == 2 &&
         unavailable.selected_cursor_creations == 1 &&
         unavailable.upper_cursor_creations == 1);

  for (auto const provider_status :
       {CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, CUGEO_GEOMETRY_CUDA_WRONG_OWNER}) {
    FakeSpatial failed{context, stream, resource, 2, 1, 1,
                       {0, 1}, {0, 0}, {2.0, 1.0},
                       {{0, 2, 2, true}}};
    failed.reject_initial_capacity = false;
    failed.enable_upper({3.0, 2.0}, {{0, 2, 2, true}});
    failed.upper_create_status = provider_status;
    auto failed_key = nullable_int64({1, 2}, {}, stream, resource);
    ::cudf::table_view failed_keys{{failed_key->view()}};
    LifetimeState failed_lifetime{context};
    expect_status(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, [&] {
      (void)execute_point_region_knn_average_top_k(
          request_for(failed, failed_keys, 1), stream, resource,
          lifetime_ops(failed_lifetime), {lease_quarantine, &failed},
          fake_ops(failed), real_native_relational_ops());
    });
    expect_lifetime_retired(failed_lifetime);
    assert(failed.cursor_creations == 0 &&
           failed.upper_cursor_creations == 0);
  }

  FakeSpatial cancelled{context, stream, resource, 2, 1, 1,
                        {0, 1}, {0, 0}, {2.0, 1.0},
                        {{0, 2, 2, true}}};
  cancelled.reject_initial_capacity = false;
  cancelled.enable_upper({3.0, 2.0}, {{0, 2, 2, true}});
  cancelled.upper_next_status = CUGEO_GEOMETRY_CUDA_CANCELLED;
  auto cancelled_key = nullable_int64({1, 2}, {}, stream, resource);
  ::cudf::table_view cancelled_keys{{cancelled_key->view()}};
  LifetimeState cancelled_lifetime{context};
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)execute_point_region_knn_average_top_k(
        request_for(cancelled, cancelled_keys, 1), stream, resource,
        lifetime_ops(cancelled_lifetime), {lease_quarantine, &cancelled},
        fake_ops(cancelled), real_native_relational_ops());
  });
  expect_lifetime_retired(cancelled_lifetime);
  assert(cancelled.upper_cursor_creations == 1 &&
         cancelled.upper_cursor_cancellations == 1 &&
         cancelled.upper_cursor_releases == 1 &&
         cancelled.cursor_creations == 0);

  FakeSpatial lease_failed{context, stream, resource, 2, 1, 1,
                           {0, 1}, {0, 0}, {2.0, 1.0},
                           {{0, 2, 2, true}}};
  lease_failed.reject_initial_capacity = false;
  lease_failed.enable_upper({3.0, 2.0}, {{0, 2, 2, true}});
  lease_failed.fail_lease_release_call = 1;
  auto lease_key = nullable_int64({1, 2}, {}, stream, resource);
  ::cudf::table_view lease_keys{{lease_key->view()}};
  LifetimeState lease_lifetime{context};
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)execute_point_region_knn_average_top_k(
        request_for(lease_failed, lease_keys, 1), stream, resource,
        lifetime_ops(lease_lifetime), {lease_quarantine, &lease_failed},
        fake_ops(lease_failed), real_native_relational_ops());
  });
  expect_lifetime_retired(lease_lifetime);
  assert(lease_failed.upper_cursor_creations == 1 &&
         lease_failed.upper_cursor_cancellations == 1 &&
         lease_failed.quarantined_leases == 1 &&
         lease_failed.quarantined_lease ==
             reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&lease_failed));
  cugeo_geometry_cuda_diagnostic diagnostic{};
  diagnostic.struct_size = sizeof(diagnostic);
  assert(fake_lease_release(&lease_failed, lease_failed.quarantined_lease,
                            &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  lease_failed.quarantined_lease = nullptr;
}

}
