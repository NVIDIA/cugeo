// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


// The SDK driver alone: one FLOAT64 metric column over the whole domain.
PointPairMetricColumn run_column(Case const& test, Environment& environment,
                                 PointPairMetricSpatialOps const& ops,
                                 std::uint64_t first_row = 0,
                                 std::optional<std::uint64_t> rows = {})
{
  assert(test.left.size() == test.right.size());
  auto const stream = ::cuda::stream_ref{*environment.stream};
  auto const resource =
      rmm::device_async_resource_ref{*environment.resource};
  auto left = upload_points(environment.spatial_context.get(), test.left,
                            test.left_srid, 301);
  auto right = upload_points(environment.spatial_context.get(), test.right,
                             test.right_srid, 401);
  auto memory = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  spatial(cugeo_geometry_cuda_context_get_memory_info(environment.spatial_context.get(),
                                        &memory, &diagnostic),
          diagnostic);
  PointPairMetricPagesRequest const request{
      environment.spatial_context.get(), left.get(), right.get(),
      rows.value_or(test.left.size()), test.page_capacity,
      environment.cuda_context, environment.device, memory.provider,
      memory.owned_device_bytes, test.collect_timing, first_row};
  auto output = point_pair_metric_column(
      request, stream, resource,
      {quarantine_lease, &environment.lease_quarantine}, ops);
  runtime(cudaStreamSynchronize(stream.get()));
  return output;
}

void verify_column(Case const& test, PointPairMetricColumn const& output,
                   Environment& environment)
{
  auto const stream = ::cuda::stream_ref{*environment.stream};
  auto const& metric = *output.metric;
  assert(metric.type().id() == ::cudf::type_id::FLOAT64);
  assert(metric.size() == static_cast<::cudf::size_type>(test.left.size()));
  auto const view = metric.view();
  auto const values = copy_values<double>(view, stream);
  ::cudf::size_type nulls{};
  for (std::size_t row = 0; row < test.left.size(); ++row) {
    auto const& left = test.left[row];
    auto const& right = test.right[row];
    auto const null = left.state == CUGEO_GEOMETRY_CUDA_NULL || right.state == CUGEO_GEOMETRY_CUDA_NULL;
    nulls += null ? 1 : 0;
    assert(valid(view, row, stream) == !null);
    if (null) continue;
    auto expected = 0.0;
    if (left.state != CUGEO_GEOMETRY_CUDA_EMPTY && right.state != CUGEO_GEOMETRY_CUDA_EMPTY) {
      auto const dx = left.x - right.x;
      auto const dy = left.y - right.y;
      expected = std::sqrt(dx * dx + dy * dy);
    }
    assert(std::bit_cast<std::uint64_t>(values[row]) ==
           std::bit_cast<std::uint64_t>(expected));
  }
  assert(metric.null_count() == nulls);
  auto const& telemetry = output.telemetry;
  assert(telemetry.emitted_rows == test.left.size());
  assert(telemetry.row_identity_checks == test.left.size());
  assert(telemetry.identity_fences == telemetry.lease_retirements);
  assert(telemetry.provider.null_rows == static_cast<std::uint64_t>(nulls));
  assert(telemetry.spatial_memory_reconciled);
  assert(telemetry.spatial_owned_before == telemetry.spatial_owned_after);
  assert(environment.lease_quarantine.calls == 0);
}

Case driver_case()
{
  Case test;
  test.left = {{0, 0, 1000, 0, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZ},
               {3, 4},
               {7, 8, 0, 0, CUGEO_GEOMETRY_CUDA_NULL},
               {7, 8},
               {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY},
               {2, 2},
               {-0.0, +0.0},
               {0.1, 0.2}};
  test.right = {{3, 4, -1000, 9, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZM},
                {0, 0},
                {0, 0},
                {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL},
                {9, 9},
                {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY},
                {+0.0, -0.0},
                {-0.3, 0.7}};
  return test;
}

// A dense sub-range [first_row, first_row + rows) of both inputs equals the
// same rows of the whole-domain column, bit for bit, validity included.
void driver_column_dense_sub_range()
{
  auto test = driver_case();
  test.page_capacity = 64;
  Environment whole_environment(64);
  auto const whole = run_column(test, whole_environment, real_ops());
  auto const whole_stream = ::cuda::stream_ref{*whole_environment.stream};
  auto const whole_values = copy_values<double>(whole.metric->view(), whole_stream);
  struct Range final {
    std::uint64_t first;
    std::uint64_t rows;
  };
  for (std::uint64_t const page_capacity : {1U, 3U, 64U}) {
    for (auto const range : {Range{2, 5}, Range{0, 8}, Range{7, 1}, Range{8, 0}}) {
      test.page_capacity = page_capacity;
      Environment environment(64);
      auto const stream = ::cuda::stream_ref{*environment.stream};
      auto const output =
          run_column(test, environment, real_ops(), range.first, range.rows);
      auto const view = output.metric->view();
      assert(static_cast<std::uint64_t>(view.size()) == range.rows);
      auto const values = copy_values<double>(view, stream);
      for (std::uint64_t row = 0; row < range.rows; ++row) {
        auto const source = range.first + row;
        auto const present = valid(whole.metric->view(), source, whole_stream);
        assert(valid(view, row, stream) == present);
        assert(!present || std::bit_cast<std::uint64_t>(values[row]) ==
               std::bit_cast<std::uint64_t>(whole_values[source]));
      }
      assert(output.telemetry.emitted_rows == range.rows);
      assert(output.telemetry.provider.first_row == range.first);
      assert(output.telemetry.spatial_memory_reconciled);
      assert(environment.lease_quarantine.calls == 0);
    }
  }
}

void driver_column_null_empty_and_single_row_pages()
{
  for (std::uint64_t const page_capacity : {1U, 3U, 64U}) {
    auto test = driver_case();
    test.page_capacity = page_capacity;
    test.collect_timing = page_capacity == 1;
    Environment environment(64);
    auto output = run_column(test, environment, real_ops());
    verify_column(test, output, environment);
    auto const rows = test.left.size();
    auto const expected_pages = (rows + page_capacity - 1) / page_capacity;
    assert(output.telemetry.pages == expected_pages);
    assert(output.telemetry.lease_retirements == expected_pages);
    assert(output.telemetry.maximum_page_rows ==
           std::min<std::uint64_t>(rows, page_capacity));
    assert(output.telemetry.capacity_retries == 0);
    assert(output.telemetry.provider.empty_rows == 2);
    assert((output.telemetry.provider_advance_host_ms > 0.0) ==
           test.collect_timing);
  }

  // An empty domain completes on its first, empty page with no borrow.
  Case empty;
  Environment empty_environment(1);
  auto empty_output = run_column(empty, empty_environment, real_ops());
  verify_column(empty, empty_output, empty_environment);
  assert(empty_output.telemetry.pages == 1);
  assert(empty_output.telemetry.lease_retirements == 0);
}

void driver_srid_rules()
{
  auto mixed = driver_case();
  mixed.left_srid = 4326;
  mixed.right_srid = 3857;
  Environment mixed_environment(64);
  Injection mixed_injection{Injection::Mode::none};
  auto mixed_ops = injected_ops(mixed_injection);
  expect_status(CUGEO_GEOMETRY_CUDF_MIXED_SRID, [&] {
    (void)run_column(mixed, mixed_environment, mixed_ops);
  });
  assert(mixed_injection.live_cursors == 0 &&
         mixed_injection.live_results == 0 &&
         mixed_injection.live_leases == 0);

  // Rows with a NULL side never compare SRIDs.
  Case suppressed;
  suppressed.left = {{0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL}, {1, 1}};
  suppressed.right = {{1, 1}, {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL}};
  suppressed.left_srid = 4326;
  suppressed.right_srid = 3857;
  Environment suppressed_environment(2);
  auto output = run_column(suppressed, suppressed_environment, real_ops());
  verify_column(suppressed, output, suppressed_environment);
}

void driver_capacity_halving()
{
  auto test = driver_case();
  test.page_capacity = 4;
  Environment environment(64);
  Injection injection{Injection::Mode::capacity_retry};
  auto ops = injected_ops(injection);
  auto output = run_column(test, environment, ops);
  verify_column(test, output, environment);
  assert(output.telemetry.capacity_retries == 2);
  assert(output.telemetry.effective_page_capacity == 1);
  assert(output.telemetry.pages == test.left.size());
  assert(injection.live_cursors == 0 && injection.live_results == 0 &&
         injection.live_leases == 0 && injection.cancel_calls == 0);
}

// Fails each status-returning SDK call in turn, until a run makes no more
// calls than the failure index. Every failure surfaces as a status error and
// leaves no cursor, page or lease live; a failed lease release is quarantined.
void driver_failure_at_every_sdk_call()
{
  auto test = driver_case();
  test.page_capacity = 3;
  std::size_t failures{};
  for (std::size_t fail_at = 0;; ++fail_at) {
    assert(fail_at < 1000);
    Environment environment(64);
    Injection injection{Injection::Mode::fail_nth};
    injection.fail_at = fail_at;
    auto ops = injected_ops(injection);
    std::optional<PointPairMetricColumn> output;
    try {
      output.emplace(run_column(test, environment, ops));
    } catch (StatusError const& error) {
      assert(error.status() != CUGEO_GEOMETRY_CUDF_SUCCESS);
    }
    if (environment.lease_quarantine.token != nullptr) {
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      spatial(real_ops().lease_release(
                  nullptr, environment.lease_quarantine.token, &diagnostic),
              diagnostic);
      environment.lease_quarantine.token = nullptr;
      --injection.live_leases;
    }
    assert(injection.live_cursors == 0 && injection.live_results == 0 &&
           injection.live_leases == 0);
    if (!injection.failed) {
      assert(output.has_value());
      verify_column(test, *output, environment);
      assert(failures == fail_at && failures > 10);
      return;
    }
    assert(!output.has_value());
    ++failures;
  }
}

// After a failure inside the page loop the driver refuses progress.
void driver_refuses_progress_after_a_failure()
{
  auto test = driver_case();
  test.page_capacity = 3;
  std::size_t refusals{};
  for (std::size_t fail_at = 0; fail_at < 64; ++fail_at) {
    Environment environment(64);
    Injection injection{Injection::Mode::fail_nth};
    injection.fail_at = fail_at;
    auto const ops = injected_ops(injection);
    auto const stream = ::cuda::stream_ref{*environment.stream};
    auto left = upload_points(environment.spatial_context.get(), test.left,
                              test.left_srid, 301);
    auto right = upload_points(environment.spatial_context.get(), test.right,
                               test.right_srid, 401);
    auto memory = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    spatial(cugeo_geometry_cuda_context_get_memory_info(environment.spatial_context.get(),
                                          &memory, &diagnostic),
            diagnostic);
    PointPairMetricPagesRequest const request{
        environment.spatial_context.get(), left.get(), right.get(),
        test.left.size(), test.page_capacity, environment.cuda_context,
        environment.device, memory.provider, memory.owned_device_bytes, false};
    std::optional<PointPairMetricPages> pages;
    try {
      pages.emplace(request, stream,
                    rmm::device_async_resource_ref{*environment.resource},
                    PointPairMetricLeaseQuarantine{quarantine_lease,
                                                   &environment.lease_quarantine},
                    ops);
    } catch (StatusError const&) {
      continue;
    }
    PointPairMetricPage page;
    try {
      while (pages->next(page)) pages->release_page();
      (void)pages->finish();
    } catch (StatusError const&) {
      for (int attempt = 0; attempt < 2; ++attempt) {
        try {
          if (attempt == 0) (void)pages->next(page);
          else (void)pages->finish();
          assert(false && "a failed driver made progress");
        } catch (StatusError const& error) {
          assert(error.status() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE &&
                 std::string_view{error.what()}.find("used after a failure") !=
                     std::string_view::npos);
        }
      }
      ++refusals;
    }
    pages.reset();
    if (environment.lease_quarantine.token != nullptr) {
      spatial(real_ops().lease_release(
                  nullptr, environment.lease_quarantine.token, &diagnostic),
              diagnostic);
      environment.lease_quarantine.token = nullptr;
    }
  }
  assert(refusals > 3);
}

cugeo_geometry_cuda_memory_info context_memory(Environment& environment)
{
  auto memory = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  spatial(cugeo_geometry_cuda_context_get_memory_info(environment.spatial_context.get(),
                                        &memory, &diagnostic),
          diagnostic);
  return memory;
}

// A prepared index of three Points that lives as long as the fixture. Each
// keep_a_mirror_block() evaluates cugeo_geometry_cuda_evaluate_region_pairs_device over two
// pairs of its rows and releases the result; the context then keeps the
// call's control-mirror block (api.h, cugeo_geometry_cuda_pinned_allocator).
class PairsFixture final {
 public:
  explicit PairsFixture(Environment& environment)
      : environment_(environment),
        targets_(upload_points(environment.spatial_context.get(),
                               {{0, 0}, {5, 5}, {0, 0}}, 0, 601))
  {
    std::vector<std::int64_t> keys{0, 1, 2};
    std::vector<std::uint8_t> key_validity(keys.size(), 1);
    auto group_keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
    group_keys.values = keys.data();
    group_keys.validity = key_validity.data();
    group_keys.rows = keys.size();
    group_keys.version_hi = 0x602;
    group_keys.version_lo = 0x603;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_index* index{};
    spatial(cugeo_geometry_cuda_index_prepare(environment.spatial_context.get(),
                                targets_.get(), &group_keys, &index, nullptr,
                                &diagnostic),
            diagnostic);
    index_.reset(index);
  }

  // The context's memory once the call's result is released.
  cugeo_geometry_cuda_memory_info keep_a_mirror_block()
  {
    auto const stream = environment_.stream->value();
    std::array<std::uint64_t, 4> const maps{0, 0, 2, 1};
    CUdeviceptr rows{};
    driver(cuMemAlloc(&rows, sizeof(maps)));
    driver(cuMemcpyHtoDAsync(rows, maps.data(), sizeof(maps),
                             reinterpret_cast<CUstream>(stream)));
    auto pairs = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_region_pairs_desc>();
    pairs.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    pairs.count = 2;
    pairs.left_rows = reinterpret_cast<std::uint64_t const*>(rows);
    pairs.right_rows = reinterpret_cast<std::uint64_t const*>(rows) + 2;
    pairs.left_rows_bytes = pairs.right_rows_bytes = 2 * sizeof(std::uint64_t);
    pairs.cuda_context = environment_.cuda_context;
    pairs.producer_stream = reinterpret_cast<CUstream>(stream);
    pairs.device_ordinal = environment_.device;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* result{};
    spatial(cugeo_geometry_cuda_evaluate_region_pairs_device(
                environment_.spatial_context.get(), index_.get(), index_.get(),
                &pairs, &result, nullptr, &diagnostic),
            diagnostic);
    // Row 0 equals row 2 and differs from row 1 (ST_Intersects of Points).
    std::array<std::uint8_t, 2> values{};
    std::array<std::uint8_t, 2> validity{};
    spatial(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(),
                                            validity.data(), 2, &diagnostic),
            diagnostic);
    cugeo_geometry_cuda_result_release(result);
    assert(validity[0] == 1 && validity[1] == 1 && values[0] != 0 &&
           values[1] == 0);
    runtime(cudaStreamSynchronize(stream));
    driver(cuMemFree(rows));
    return context_memory(environment_);
  }

 private:
  Environment& environment_;
  Geometry targets_;
  std::unique_ptr<cugeo_geometry_cuda_index, decltype(&cugeo_geometry_cuda_index_release)> index_{
      nullptr, &cugeo_geometry_cuda_index_release};
};

// The point-pair metric cursor pins no control mirror, but a stage can start
// beside a block an earlier call of the context left kept, and the
// context's host admissions free the kept blocks when its budget needs their
// bytes (api.h, cugeo_geometry_cuda_pinned_allocator). Both stages reconcile: one under a
// roomy budget, which leaves the block kept, and one under a budget that
// admits the region-pair call and the metric stage but not the metric stage
// beside the kept block, whose admissions free it.
void driver_reconciles_beside_kept_mirror_blocks()
{
  auto test = driver_case();
  test.page_capacity = 3;
  std::uint64_t kept{};
  std::uint64_t pairs_peak{};
  std::uint64_t peak{};
  {
    Environment environment(64);
    {
      PairsFixture fixture{environment};
      auto const memory = fixture.keep_a_mirror_block();
      kept = memory.host_kept_bytes;
      pairs_peak = memory.host_reserved_peak_bytes;
      assert(kept != 0);
      auto const output = run_column(test, environment, real_ops());
      verify_column(test, output, environment);
      assert(output.telemetry.spatial_host_kept_before == kept &&
             output.telemetry.spatial_host_kept_after == kept);
    }
    auto const memory = context_memory(environment);
    peak = memory.host_reserved_peak_bytes;
    // A kept block stays charged to the reserved host bytes.
    assert(memory.host_kept_bytes == kept &&
           memory.host_reserved_bytes == kept);
  }
  auto const budget = std::max(pairs_peak, peak - kept);
  assert(budget < peak);
  {
    Environment environment(64, budget);
    PairsFixture fixture{environment};
    assert(fixture.keep_a_mirror_block().host_kept_bytes == kept);
    auto const output = run_column(test, environment, real_ops());
    verify_column(test, output, environment);
    assert(output.telemetry.spatial_host_kept_before == kept &&
           output.telemetry.spatial_host_kept_after == 0);
  }
}

// Reserved host bytes the stage does not return fail finish() with the
// reconciliation status beside a kept control-mirror block, which excuses
// only its own change. The surplus is reported only once the cursor is
// released, so no earlier check can refuse it.
void driver_refuses_host_bytes_beside_kept_mirror_blocks()
{
  auto test = driver_case();
  test.page_capacity = 3;
  Environment environment(64);
  PairsFixture fixture{environment};
  auto const kept = fixture.keep_a_mirror_block().host_kept_bytes;
  assert(kept != 0);
  Injection injection{Injection::Mode::none};
  injection.host_surplus = 1;
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)run_column(test, environment, injected_ops(injection));
  });
  assert(injection.cursor_released && injection.kept_beside_surplus == kept);
  assert(injection.live_cursors == 0 && injection.live_results == 0 &&
         injection.live_leases == 0);
}

// A context-memory reading whose kept control-mirror bytes exceed the
// reserved host bytes that count them fails the stage with the identity
// status. Every reading carries the same excess, so consecutive readings
// differ by nothing and the reconciliation between them cannot refuse it.
void driver_refuses_kept_bytes_beyond_reserved_bytes()
{
  auto test = driver_case();
  test.page_capacity = 3;
  Environment environment(64);
  Injection injection{Injection::Mode::none};
  injection.kept_surplus = 1;
  expect_status(
      CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
      [&] { (void)run_column(test, environment, injected_ops(injection)); },
      "kept bytes beyond the reserved bytes");
  assert(injection.kept_surplus_readings != 0);
  assert(injection.live_cursors == 0 && injection.live_results == 0 &&
         injection.live_leases == 0);
}
