// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_pair_metric.hpp"
#include "driver_failure_latch.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "provider_lifecycle.hpp"
#include "checked.hpp"
#include "spatial_memory_snapshot.hpp"
#include "spatial_status.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

enum WorkingColumn : ::cudf::size_type {
  kRowIdColumn = 0,
  kLineColumn = 1,
  kRatioColumn = 2,
  kReportedColumn = 3,
  kKeyColumn = 4,
};

using HostClock = std::chrono::steady_clock;

double elapsed_host_ms(HostClock::time_point started) noexcept
{
  return std::chrono::duration<double, std::milli>(HostClock::now() - started)
      .count();
}

void require_spatial(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic,
                     char const* subject)
{
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, subject);
  }
}

void observe_stats(PointPairMetricPagesTelemetry& telemetry,
                   std::uint64_t spatial_baseline_owned_bytes,
                   std::uint64_t call_start_owned_bytes,
                   cugeo_geometry_cuda_stats const& stats)
{
  telemetry.logical_pin_upper_bytes = std::max(
      telemetry.logical_pin_upper_bytes,
      point_pair_metric_logical_pin_upper_bytes(stats));
  telemetry.physical_union_peak_bytes = std::max(
      telemetry.physical_union_peak_bytes,
      point_pair_metric_physical_union_peak_bytes(
          spatial_baseline_owned_bytes, call_start_owned_bytes, stats));
}

void require_ops(PointPairMetricSpatialOps const& ops,
                 PointPairMetricLeaseQuarantine const& quarantine)
{
  if (ops.context_memory == nullptr || ops.cursor_create == nullptr ||
      ops.cursor_release == nullptr || ops.cursor_next == nullptr ||
      ops.cursor_cancel == nullptr || ops.cursor_info == nullptr ||
      ops.cursor_telemetry == nullptr || ops.result_release == nullptr ||
      ops.result_info == nullptr || ops.borrow_metrics == nullptr ||
      ops.lease_release == nullptr || quarantine.take == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "point-pair metric operation table");
  }
}

class CursorOwner final {
 public:
  explicit CursorOwner(PointPairMetricSpatialOps const& ops) noexcept
      : ops_(&ops)
  {
  }
  CursorOwner(CursorOwner const&) = delete;
  CursorOwner& operator=(CursorOwner const&) = delete;
  ~CursorOwner() noexcept { reset(); }

  [[nodiscard]] cugeo_geometry_cuda_point_pair_metric_cursor** output() noexcept {
    return &value_;
  }
  [[nodiscard]] cugeo_geometry_cuda_point_pair_metric_cursor* get() const noexcept {
    return value_;
  }
  void mark_done() noexcept { done_ = true; }
  void reset() noexcept
  {
    if (value_ == nullptr) return;
    if (!done_) {
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      (void)ops_->cursor_cancel(ops_->state, value_, &diagnostic);
    }
    ops_->cursor_release(ops_->state, value_);
    value_ = nullptr;
  }

 private:
  PointPairMetricSpatialOps const* ops_{};
  cugeo_geometry_cuda_point_pair_metric_cursor* value_{};
  bool done_{};
};

class ResultOwner final {
 public:
  explicit ResultOwner(PointPairMetricSpatialOps const& ops) noexcept
      : ops_(&ops)
  {
  }
  ResultOwner(ResultOwner const&) = delete;
  ResultOwner& operator=(ResultOwner const&) = delete;
  ~ResultOwner() noexcept
  {
    if (value_ != nullptr) ops_->result_release(ops_->state, value_);
  }
  [[nodiscard]] cugeo_geometry_cuda_result** output() noexcept { return &value_; }
  [[nodiscard]] cugeo_geometry_cuda_result* get() const noexcept { return value_; }

 private:
  PointPairMetricSpatialOps const* ops_{};
  cugeo_geometry_cuda_result* value_{};
};

class LeaseOwner final {
 public:
  LeaseOwner(PointPairMetricSpatialOps const& ops, PointPairMetricLeaseQuarantine quarantine) noexcept
      : owner_({ops.state, ops.lease_release}, {quarantine.state, quarantine.take}) {}
  [[nodiscard]] cugeo_geometry_cuda_device_lease** output() {
    return owner_.output("borrow point-pair metric device lease");
  }
  [[nodiscard]] cugeo_geometry_cuda_device_lease* get() const noexcept { return owner_.get(); }
  void release() { owner_.release("release point-pair metric device lease"); }
 private:
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> owner_;
};

cugeo_geometry_cuda_memory_info context_memory_info(
    cugeo_geometry_cuda_context* spatial_context, std::uint32_t provider,
    std::int32_t device_ordinal, PointPairMetricSpatialOps const& ops,
    char const* subject)
{
  auto output = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(ops.context_memory(ops.state, spatial_context, &output,
                                     &diagnostic),
                  diagnostic, subject);
  if (output.provider != provider || output.device_ordinal != device_ordinal ||
      output.owned_device_bytes > output.owned_device_peak_bytes ||
      (output.owned_device_limit != 0 &&
       output.owned_device_bytes > output.owned_device_limit) ||
      output.host_kept_bytes > output.host_reserved_bytes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-pair metric context memory identity");
  }
  return output;
}

void record_before(PointPairMetricPagesTelemetry& output,
                   cugeo_geometry_cuda_memory_info const& value)
{
  output.spatial_owned_before = value.owned_device_bytes;
  output.spatial_host_before = value.host_reserved_bytes;
  output.spatial_host_kept_before = value.host_kept_bytes;
}

void reconcile_after(PointPairMetricPagesTelemetry& output,
                     cugeo_geometry_cuda_memory_info const& before,
                     cugeo_geometry_cuda_memory_info const& after)
{
  output.spatial_owned_after = after.owned_device_bytes;
  output.spatial_host_after = after.host_reserved_bytes;
  output.spatial_host_kept_after = after.host_kept_bytes;
  auto const identity_matches =
      before.provider == after.provider &&
      before.device_ordinal == after.device_ordinal &&
      before.owned_device_limit == after.owned_device_limit &&
      before.host_limit == after.host_limit;
  auto const current_reconciled =
      before.owned_device_bytes == after.owned_device_bytes &&
      held_host_bytes(before) == held_host_bytes(after);
  if (!identity_matches || !current_reconciled ||
      after.owned_device_peak_bytes < before.owned_device_peak_bytes ||
      after.host_reserved_peak_bytes < before.host_reserved_peak_bytes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-pair metric spatial memory reconciliation");
  }
  output.spatial_memory_reconciled = true;
}

cugeo_geometry_cuda_status real_cursor_create(
    void*, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* left,
    cugeo_geometry_cuda_geometry* right, cugeo_geometry_cuda_point_pair_metric_request const* request,
    cugeo_geometry_cuda_point_pair_metric_cursor** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_pair_metric_cursor_create(
      context, left, right, request, output, stats, diagnostic);
}

cugeo_geometry_cuda_status real_context_memory(void*, cugeo_geometry_cuda_context* context,
                                 cugeo_geometry_cuda_memory_info* output,
                                 cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_context_get_memory_info(context, output, diagnostic);
}

void real_cursor_release(void*,
                         cugeo_geometry_cuda_point_pair_metric_cursor* cursor) noexcept
{
  cugeo_geometry_cuda_point_pair_metric_cursor_release(cursor);
}

cugeo_geometry_cuda_status real_cursor_next(void*, cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
                              std::uint64_t capacity, cugeo_geometry_cuda_result** output,
                              cugeo_geometry_cuda_stats* stats,
                              cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_pair_metric_cursor_next(cursor, capacity, output, stats,
                                              diagnostic);
}

cugeo_geometry_cuda_status real_cursor_cancel(void*, cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_pair_metric_cursor_cancel(cursor, diagnostic);
}

cugeo_geometry_cuda_status real_cursor_info(
    void*, cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
    cugeo_geometry_cuda_point_pair_metric_cursor_info* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_pair_metric_cursor_get_info(cursor, output, diagnostic);
}

cugeo_geometry_cuda_status real_cursor_telemetry(
    void*, cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
    cugeo_geometry_cuda_point_pair_metric_cursor_telemetry* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_pair_metric_cursor_get_telemetry(cursor, output,
                                                       diagnostic);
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

cugeo_geometry_cuda_status real_borrow_metrics(
    void*, cugeo_geometry_cuda_result* result, CUstream stream,
    cugeo_geometry_cuda_cuda_point_pair_metric_result_view* output,
    cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_result_borrow_point_pair_metrics_device(
      result, stream, output, lease, diagnostic);
}

cugeo_geometry_cuda_status real_lease_release(void*, cugeo_geometry_cuda_device_lease* lease,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_device_lease_release(lease, diagnostic);
}

PointPairMetricSpatialOps const kRealOps{
    real_context_memory,   real_cursor_create,  real_cursor_release,
    real_cursor_next,      real_cursor_cancel,  real_cursor_info,
    real_cursor_telemetry, real_result_release, real_result_info,
    real_borrow_metrics,   real_lease_release,  nullptr};

}

PointPairMetricSpatialOps const&
real_point_pair_metric_spatial_ops() noexcept
{
  return kRealOps;
}

std::uint64_t point_pair_metric_logical_pin_upper_bytes(
    cugeo_geometry_cuda_stats const& stats)
{
  return checked_add(stats.retained_bytes, stats.scratch_bytes,
                     "point-pair metric logical pin upper bound");
}

std::uint64_t point_pair_metric_physical_union_peak_bytes(
    std::uint64_t spatial_baseline_owned_bytes,
    std::uint64_t call_start_owned_bytes, cugeo_geometry_cuda_stats const& stats)
{
  if (call_start_owned_bytes < spatial_baseline_owned_bytes ||
      stats.context_owned_device_bytes < spatial_baseline_owned_bytes ||
      stats.planned_peak < stats.runtime_baseline) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-pair metric physical union telemetry");
  }
  auto const start_delta =
      call_start_owned_bytes - spatial_baseline_owned_bytes;
  auto const reserved_delta = stats.planned_peak - stats.runtime_baseline;
  if (reserved_delta >
      std::numeric_limits<std::uint64_t>::max() - start_delta) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-pair metric physical union telemetry");
  }
  auto const transient_peak = start_delta + reserved_delta;
  auto const end_delta =
      stats.context_owned_device_bytes - spatial_baseline_owned_bytes;
  return std::max(end_delta, transient_peak);
}

struct PointPairMetricPages::State final {
  State(PointPairMetricPagesRequest const& value, ::cuda::stream_ref stream,
        rmm::device_async_resource_ref resource,
        PointPairMetricLeaseQuarantine const& lease_quarantine,
        PointPairMetricSpatialOps const& spatial_ops)
      : request(value),
        execution_stream(stream),
        query_resource(resource),
        ops(spatial_ops),
        cursor(spatial_ops),
        reusable_lease(spatial_ops, lease_quarantine)
  {
  }

  PointPairMetricPagesRequest request;
  ::cuda::stream_ref execution_stream;
  rmm::device_async_resource_ref query_resource;
  PointPairMetricSpatialOps const& ops;
  PointPairMetricPagesTelemetry telemetry{};
  cugeo_geometry_cuda_memory_info before{};
  CursorOwner cursor;
  LeaseOwner reusable_lease;
  // Declared after the cursor so that unwinding retires the lease, then the
  // page, then the cursor.
  std::optional<ResultOwner> page;
  std::optional<LeaseOwner> lease;
  cugeo_geometry_cuda_point_pair_metric_cursor_info page_cursor{};
  std::uint64_t capacity{};
  std::uint64_t previous_scanned{};
  std::uint64_t submitted_launches{};
  std::uint64_t emitted{};
  bool done{};
  bool finished{};
  // An exception left a driver method (DriverFailureLatch).
  bool failed{};

  // Retires the page's result; on the cursor's last page, validates and
  // marks the cursor complete first.
  void settle_page()
  {
    previous_scanned = page_cursor.scanned_rows;
    if (page_cursor.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
      if (page_cursor.terminal_status != CUGEO_GEOMETRY_CUDA_SUCCESS ||
          page_cursor.scanned_rows != request.rows ||
          page_cursor.emitted_rows != request.rows) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "incomplete aligned point-pair metric cursor");
      }
      cursor.mark_done();
      done = true;
    }
    page.reset();
  }
};

namespace {

void require_pages_request(PointPairMetricPagesRequest const& request)
{
  constexpr auto maximum_rows = static_cast<std::uint64_t>(
      std::numeric_limits<::cudf::size_type>::max());
  if (request.spatial_context == nullptr || request.left_points == nullptr ||
      request.right_points == nullptr || request.cuda_context == nullptr ||
      request.device_ordinal < 0 || request.provider == 0 ||
      request.page_capacity == 0 || request.rows > maximum_rows ||
      request.page_capacity > maximum_rows ||
      request.first_row >
          std::numeric_limits<std::uint64_t>::max() - request.rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "point-pair metric page request");
  }
}

}

PointPairMetricPages::PointPairMetricPages(
    PointPairMetricPagesRequest const& request,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    PointPairMetricLeaseQuarantine const& lease_quarantine,
    PointPairMetricSpatialOps const& ops)
{
  require_pages_request(request);
  require_ops(ops, lease_quarantine);
  state_ = std::make_unique<State>(request, execution_stream, query_resource,
                                   lease_quarantine, ops);
  auto& state = *state_;
  auto& telemetry = state.telemetry;
  state.before = context_memory_info(
      request.spatial_context, request.provider, request.device_ordinal, ops,
      "inspect point-pair metric spatial memory before stage");
  if (state.before.owned_device_bytes <
      request.spatial_baseline_owned_bytes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-pair metric spatial baseline");
  }
  record_before(telemetry, state.before);

  auto cursor_request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_pair_metric_request>();
  cursor_request.flags = request.flags;
  cursor_request.first_row = request.first_row;
  cursor_request.row_count = request.rows;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto spatial_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto const call_start_owned = state.before.owned_device_bytes;
  auto provider_started = HostClock::time_point{};
  if (request.collect_timing) provider_started = HostClock::now();
  auto const status = ops.cursor_create(
      ops.state, request.spatial_context, request.left_points,
      request.right_points, &cursor_request, state.cursor.output(),
      &spatial_stats, &diagnostic);
  if (request.collect_timing) {
    telemetry.provider_advance_host_ms += elapsed_host_ms(provider_started);
  }
  if (status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
      (request.flags & CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY) != 0) {
    throw PointPairGeographyRefusal(spatial_diagnostic_message(
        diagnostic, "create geography point-pair metric cursor"));
  }
  require_spatial(status, diagnostic,
                  "create aligned point-pair metric cursor");
  if (state.cursor.get() == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "missing aligned point-pair metric cursor");
  }
  observe_stats(telemetry, request.spatial_baseline_owned_bytes,
                call_start_owned, spatial_stats);
  state.capacity = request.page_capacity;
}

PointPairMetricPages::~PointPairMetricPages() = default;

bool PointPairMetricPages::next(PointPairMetricPage& output)
{
  auto& state = *state_;
  DriverFailureLatch latch{state.failed, DriverFailureLatch::Use::kProgress,
                           "point-pair metric driver used after a failure"};
  if (state.lease.has_value()) release_page();
  auto const& request = state.request;
  auto const& ops = state.ops;
  auto& telemetry = state.telemetry;
  auto const execution_stream = state.execution_stream;
  auto const query_resource = state.query_resource;
  auto& capacity = state.capacity;
  auto& previous_scanned = state.previous_scanned;
  auto& emitted = state.emitted;
  while (!state.done) {
    state.page.emplace(ops);
    auto& page = *state.page;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto spatial_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto const call_start_owned =
        context_memory_info(request.spatial_context, request.provider,
                            request.device_ordinal, ops,
                            "inspect point-pair metric provider call memory")
            .owned_device_bytes;
    auto provider_started = HostClock::time_point{};
    if (request.collect_timing) provider_started = HostClock::now();
    auto status =
        ops.cursor_next(ops.state, state.cursor.get(), capacity,
                        page.output(), &spatial_stats, &diagnostic);
    if (request.collect_timing) {
      telemetry.provider_advance_host_ms += elapsed_host_ms(provider_started);
    }
    if (status == CUGEO_GEOMETRY_CUDA_CAPACITY && page.get() == nullptr) {
      auto retry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_pair_metric_cursor_info>();
      auto retry_diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      require_spatial(ops.cursor_info(ops.state, state.cursor.get(), &retry,
                                      &retry_diagnostic),
                      retry_diagnostic,
                      "inspect retryable point-pair metric capacity");
      if (retry.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE ||
          retry.scanned_rows != previous_scanned ||
          retry.emitted_rows != emitted ||
          retry.batches != telemetry.pages || capacity == 1) {
        throw_spatial_failure(status, diagnostic,
                              "terminal point-pair metric capacity failure");
      }
      capacity = std::max<std::uint64_t>(1, capacity / 2);
      ++telemetry.capacity_retries;
      state.page.reset();
      continue;
    }
    require_spatial(status, diagnostic,
                    "advance aligned point-pair metric cursor");
    if (page.get() == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "missing aligned point-pair metric page");
    }
    observe_stats(telemetry, request.spatial_baseline_owned_bytes,
                  call_start_owned, spatial_stats);

    auto page_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    require_spatial(
        ops.result_info(ops.state, page.get(), &page_info, &diagnostic),
        diagnostic, "inspect aligned point-pair metric page");
    if (page_info.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS ||
        page_info.provider != request.provider ||
        page_info.length > capacity || page_info.capacity < page_info.length) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "malformed aligned point-pair metric page");
    }
    ++telemetry.pages;
    telemetry.maximum_page_rows =
        std::max(telemetry.maximum_page_rows, page_info.length);
    emitted = checked_add(emitted, page_info.length,
                          "point-pair metric emitted rows");

    auto& cursor_info = state.page_cursor;
    cursor_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_pair_metric_cursor_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    require_spatial(ops.cursor_info(ops.state, state.cursor.get(),
                                    &cursor_info, &diagnostic),
                    diagnostic, "inspect aligned point-pair metric cursor");
    auto const expected_scanned = checked_add(
        previous_scanned, page_info.length,
        "point-pair metric cursor progress");
    if ((cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
         cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) ||
        cursor_info.scanned_rows != expected_scanned ||
        cursor_info.scanned_rows > request.rows ||
        cursor_info.batches != telemetry.pages ||
        cursor_info.submitted_launches < state.submitted_launches ||
        cursor_info.emitted_rows != emitted ||
        (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && page_info.length == 0)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "malformed aligned point-pair metric progress");
    }
    state.submitted_launches = cursor_info.submitted_launches;

    if (page_info.length == 0) {
      state.settle_page();
      continue;
    }
    auto metric_view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_pair_metric_result_view>();
    state.lease.emplace(std::move(state.reusable_lease));
    auto& lease = *state.lease;
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    status = ops.borrow_metrics(
        ops.state, page.get(),
        reinterpret_cast<CUstream>(execution_stream.get()), &metric_view,
        lease.output(), &diagnostic);
    require_spatial(status, diagnostic,
                    "borrow aligned point-pair metric device page");
    if (lease.get() == nullptr ||
        metric_view.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS ||
        metric_view.provider != request.provider ||
        metric_view.length != page_info.length ||
        metric_view.capacity < metric_view.length ||
        metric_view.cuda_context != request.cuda_context ||
        metric_view.device_ordinal != request.device_ordinal ||
        metric_view.source_rows == nullptr ||
        metric_view.distances == nullptr || metric_view.validity == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "malformed aligned point-pair metric device lease");
    }

    auto const page_rows = static_cast<::cudf::size_type>(metric_view.length);
    auto identity_started = HostClock::time_point{};
    if (request.collect_timing) identity_started = HostClock::now();
    ::cudf::column_view const row_ids{
        ::cudf::data_type{::cudf::type_id::UINT64}, page_rows,
        metric_view.source_rows, nullptr, 0};
    ::cudf::numeric_scalar<std::uint64_t> expected_first{
        request.first_row + previous_scanned, true, execution_stream,
        query_resource};
    auto expected_rows = ::cudf::sequence(
        page_rows, expected_first, execution_stream, query_resource);
    auto equal_rows = ::cudf::binary_operation(
        row_ids, expected_rows->view(), ::cudf::binary_operator::EQUAL,
        ::cudf::data_type{::cudf::type_id::BOOL8}, execution_stream,
        query_resource);
    auto all_rows = ::cudf::reduce(
        equal_rows->view(),
        *::cudf::make_all_aggregation<::cudf::reduce_aggregation>(),
        ::cudf::data_type{::cudf::type_id::BOOL8}, execution_stream,
        query_resource);
    auto const* all_rows_value =
        dynamic_cast<::cudf::numeric_scalar<bool> const*>(all_rows.get());
    if (all_rows_value == nullptr ||
        !all_rows_value->is_valid(execution_stream) ||
        !all_rows_value->value(execution_stream)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "malformed aligned point-pair metric row identity");
    }
    if (request.collect_timing) {
      telemetry.identity_host_ms += elapsed_host_ms(identity_started);
    }
    ++telemetry.identity_fences;
    telemetry.row_identity_checks =
        checked_add(telemetry.row_identity_checks, metric_view.length,
                    "point-pair metric row identity checks");

    output.first_row = request.first_row + previous_scanned;
    output.rows = page_rows;
    output.source_rows = row_ids;
    output.distances = {::cudf::data_type{::cudf::type_id::FLOAT64}, page_rows,
                        metric_view.distances, nullptr, 0};
    output.validity = {::cudf::data_type{::cudf::type_id::BOOL8}, page_rows,
                       metric_view.validity, nullptr, 0};
    return true;
  }
  return false;
}

void PointPairMetricPages::release_page()
{
  auto& state = *state_;
  DriverFailureLatch latch{state.failed, DriverFailureLatch::Use::kRelease, nullptr};
  if (!state.lease.has_value()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-pair metric page release without a page");
  }
  auto lease_started = HostClock::time_point{};
  if (state.request.collect_timing) lease_started = HostClock::now();
  state.lease->release();
  state.reusable_lease = std::move(*state.lease);
  if (state.request.collect_timing) {
    state.telemetry.lease_retire_host_ms += elapsed_host_ms(lease_started);
  }
  ++state.telemetry.lease_retirements;
  state.lease.reset();
  state.settle_page();
}

PointPairMetricPagesTelemetry PointPairMetricPages::finish()
{
  auto& state = *state_;
  DriverFailureLatch latch{state.failed, DriverFailureLatch::Use::kProgress,
                           "point-pair metric driver used after a failure"};
  if (!state.done || state.finished || state.lease.has_value()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-pair metric driver finished early");
  }
  state.finished = true;
  auto const& request = state.request;
  auto const& ops = state.ops;
  auto& telemetry = state.telemetry;
  auto provider = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_pair_metric_cursor_telemetry>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(ops.cursor_telemetry(ops.state, state.cursor.get(),
                                       &provider, &diagnostic),
                  diagnostic, "inspect aligned point-pair metric telemetry");
  if (provider.provider != request.provider ||
      provider.first_row != request.first_row ||
      provider.row_count != request.rows ||
      provider.scanned_rows != request.rows ||
      provider.emitted_rows != request.rows ||
      provider.valid_rows + provider.invalid_rows != request.rows ||
      provider.null_rows + provider.empty_rows + provider.evaluated_rows !=
          request.rows ||
      provider.valid_rows != provider.empty_rows + provider.evaluated_rows ||
      provider.invalid_rows != provider.null_rows ||
      provider.maximum_emitted_page_rows != telemetry.maximum_page_rows ||
      provider.effective_page_capacity > request.page_capacity ||
      provider.requested_page_capacity > request.page_capacity) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "aligned point-pair metric provider telemetry mismatch");
  }
  telemetry.provider = provider;
  telemetry.effective_page_capacity = provider.effective_page_capacity;
  telemetry.emitted_rows = state.emitted;
  state.cursor.reset();
  reconcile_after(
      telemetry, state.before,
      context_memory_info(
          request.spatial_context, request.provider, request.device_ordinal,
          ops, "inspect point-pair metric spatial memory after retirement"));
  return telemetry;
}

PointPairMetricColumn point_pair_metric_column(
    PointPairMetricPagesRequest const& request,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    PointPairMetricLeaseQuarantine const& lease_quarantine,
    PointPairMetricSpatialOps const& ops)
{
  PointPairMetricPages pages{request, execution_stream, query_resource,
                             lease_quarantine, ops};
  auto const rows = static_cast<::cudf::size_type>(request.rows);
  auto metric = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::FLOAT64}, rows,
      ::cudf::mask_state::UNALLOCATED, execution_stream, query_resource);
  auto validity = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::BOOL8}, rows,
      ::cudf::mask_state::UNALLOCATED, execution_stream, query_resource);
  auto metric_target = metric->mutable_view();
  auto validity_target = validity->mutable_view();
  PointPairMetricPage page;
  while (pages.next(page)) {
    // Absolute geometry rows back to column rows.
    if (page.first_row < request.first_row ||
        page.first_row - request.first_row > request.rows ||
        static_cast<std::uint64_t>(page.rows) >
            request.rows - (page.first_row - request.first_row)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "copy point-pair metric page");
    }
    auto const at =
        static_cast<::cudf::size_type>(page.first_row - request.first_row);
    ::cudf::copy_range_in_place(page.distances, metric_target, 0, page.rows, at,
                              execution_stream);
    ::cudf::copy_range_in_place(page.validity, validity_target, 0, page.rows, at,
                              execution_stream);
    pages.release_page();
  }
  auto telemetry = pages.finish();
  auto mask = ::cudf::bools_to_mask(validity->view(), execution_stream,
                                  query_resource);
  if (mask.first == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point-pair metric column validity mask");
  }
  cudf_compat::initialize_mask_padding(*mask.first, rows, execution_stream);
  metric->set_null_mask(std::move(*mask.first), mask.second);
  return {std::move(metric), telemetry};
}

}
