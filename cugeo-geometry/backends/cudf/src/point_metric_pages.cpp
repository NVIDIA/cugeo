// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_metric_pages.hpp"

#include "api_boundary.hpp"
#include "provider_lifecycle.hpp"
#include "checked.hpp"
#include "spatial_status.hpp"

#include <cudf/types.hpp>

#include <algorithm>
#include <bit>
#include <limits>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

void require_spatial(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic,
                     char const* subject)
{
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, subject);
  }
}

void require_ops(PointMetricSpatialOps const& ops,
                 PointMetricLeaseQuarantine const& quarantine)
{
  if (ops.context_memory == nullptr || ops.cursor_create == nullptr ||
      ops.cursor_release == nullptr ||
      ops.cursor_next == nullptr || ops.cursor_cancel == nullptr ||
      ops.cursor_info == nullptr ||
      ops.result_release == nullptr || ops.result_info == nullptr ||
      ops.borrow_metrics == nullptr || ops.lease_release == nullptr ||
      quarantine.take == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "point metric operation table");
  }
}

class CursorOwner final {
 public:
  explicit CursorOwner(PointMetricSpatialOps const& ops) noexcept : ops_(&ops) {}
  CursorOwner(CursorOwner const&) = delete;
  CursorOwner& operator=(CursorOwner const&) = delete;
  ~CursorOwner() noexcept
  {
    if (value_ == nullptr) return;
    if (!done_) {
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      (void)ops_->cursor_cancel(ops_->state, value_, &diagnostic);
    }
    ops_->cursor_release(ops_->state, value_);
  }
  [[nodiscard]] cugeo_geometry_cuda_point_metric_cursor** output() noexcept { return &value_; }
  [[nodiscard]] cugeo_geometry_cuda_point_metric_cursor* get() const noexcept { return value_; }
  void mark_done() noexcept { done_ = true; }

 private:
  PointMetricSpatialOps const* ops_{};
  cugeo_geometry_cuda_point_metric_cursor* value_{};
  bool done_{};
};

class ResultOwner final {
 public:
  explicit ResultOwner(PointMetricSpatialOps const& ops) noexcept : ops_(&ops) {}
  ResultOwner(ResultOwner const&) = delete;
  ResultOwner& operator=(ResultOwner const&) = delete;
  ~ResultOwner() noexcept
  {
    if (value_ != nullptr) ops_->result_release(ops_->state, value_);
  }
  [[nodiscard]] cugeo_geometry_cuda_result** output() noexcept { return &value_; }
  [[nodiscard]] cugeo_geometry_cuda_result* get() const noexcept { return value_; }

 private:
  PointMetricSpatialOps const* ops_{};
  cugeo_geometry_cuda_result* value_{};
};

// A live instance belongs after its page; only an empty reservation may
// outlive that page.
class LeaseOwner final {
 public:
  LeaseOwner(PointMetricSpatialOps const& ops, PointMetricLeaseQuarantine quarantine) noexcept
      : owner_({ops.state, ops.lease_release}, {quarantine.state, quarantine.take}) {}
  [[nodiscard]] cugeo_geometry_cuda_device_lease** output() {
    return owner_.output("borrow point metric device lease");
  }
  [[nodiscard]] cugeo_geometry_cuda_device_lease* get() const noexcept { return owner_.get(); }
  void release() { owner_.release("release point metric device lease"); }
 private:
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> owner_;
};

cugeo_geometry_cuda_status real_cursor_create(
    void*, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
    cugeo_geometry_cuda_geometry* literal, cugeo_geometry_cuda_point_metric_filter_request const* request,
    cugeo_geometry_cuda_point_metric_cursor** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_metric_cursor_create(context, points, literal, request,
                                          output, stats, diagnostic);
}

cugeo_geometry_cuda_status real_context_memory(void*, cugeo_geometry_cuda_context* context,
                                 cugeo_geometry_cuda_memory_info* output,
                                 cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_context_get_memory_info(context, output, diagnostic);
}

void real_cursor_release(void*, cugeo_geometry_cuda_point_metric_cursor* cursor) noexcept
{
  cugeo_geometry_cuda_point_metric_cursor_release(cursor);
}

cugeo_geometry_cuda_status real_cursor_next(void*, cugeo_geometry_cuda_point_metric_cursor* cursor,
                              std::uint64_t capacity, cugeo_geometry_cuda_result** output,
                              cugeo_geometry_cuda_stats* stats,
                              cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_metric_cursor_next(cursor, capacity, output, stats,
                                        diagnostic);
}

cugeo_geometry_cuda_status real_cursor_cancel(void*, cugeo_geometry_cuda_point_metric_cursor* cursor,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_metric_cursor_cancel(cursor, diagnostic);
}

cugeo_geometry_cuda_status real_cursor_info(void*, cugeo_geometry_cuda_point_metric_cursor* cursor,
                              cugeo_geometry_cuda_point_metric_cursor_info* output,
                              cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_point_metric_cursor_get_info(cursor, output, diagnostic);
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
    cugeo_geometry_cuda_cuda_point_metric_result_view* output, cugeo_geometry_cuda_device_lease** lease,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_result_borrow_point_metrics_device(result, stream, output,
                                                   lease, diagnostic);
}

cugeo_geometry_cuda_status real_lease_release(void*, cugeo_geometry_cuda_device_lease* lease,
                                cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return cugeo_geometry_cuda_device_lease_release(lease, diagnostic);
}

PointMetricSpatialOps const kRealOps{
    real_context_memory,      real_cursor_create,
    real_cursor_release,
    real_cursor_next,         real_cursor_cancel,
    real_cursor_info,
    real_result_release,      real_result_info,
    real_borrow_metrics,      real_lease_release,
    nullptr};

}

PointMetricSpatialOps const& real_point_metric_spatial_ops() noexcept
{
  return kRealOps;
}

PointMetricPageScanTelemetry scan_point_metric_pages(
    PointMetricPageScanRequest const& request, ::cuda::stream_ref execution_stream,
    PointMetricLeaseQuarantine const& lease_quarantine,
    void (*sink)(void*, PointMetricPage const&), void* sink_state,
    PointMetricBeforeCall before_call, void* before_state,
    PointMetricSpatialOps const& ops)
{
  constexpr auto maximum_rows = static_cast<std::uint64_t>(
      std::numeric_limits<::cudf::size_type>::max());
  if (request.spatial_context == nullptr || request.points == nullptr ||
      request.literal == nullptr || request.cuda_context == nullptr ||
      sink == nullptr || request.page_capacity == 0 ||
      request.point_rows > maximum_rows ||
      request.page_capacity > maximum_rows ||
      (request.unbounded && request.radius_bits != 0)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "point metric page scan request");
  }
  require_ops(ops, lease_quarantine);
  auto before = [&](char const* subject) {
    if (before_call != nullptr) before_call(before_state, subject);
  };
  // The provider identity every page and lease must carry.
  auto memory = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(ops.context_memory(ops.state, request.spatial_context, &memory,
                                     &diagnostic),
                  diagnostic, "inspect point metric context memory");
  auto const provider = memory.provider;
  if (memory.device_ordinal != request.device_ordinal) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "point metric context memory identity");
  }

  auto cursor_request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_metric_filter_request>();
  cursor_request.flags = request.unbounded ? std::uint32_t{CUGEO_GEOMETRY_CUDA_POINT_METRIC_UNBOUNDED}
                                           : std::uint32_t{0};
  cursor_request.literal_row = request.literal_row;
  cursor_request.first_row = 0;
  cursor_request.row_count = request.point_rows;
  cursor_request.radius = std::bit_cast<double>(request.radius_bits);
  PointMetricPageScanTelemetry telemetry;
  CursorOwner cursor{ops};
  before("create point metric cursor");
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto status = ops.cursor_create(ops.state, request.spatial_context,
                                  request.points, request.literal,
                                  &cursor_request, cursor.output(), nullptr,
                                  &diagnostic);
  require_spatial(status, diagnostic, "create point metric cursor");
  if (cursor.get() == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing point metric cursor");
  }

  std::uint64_t capacity = request.page_capacity;
  std::uint64_t previous_scanned{};
  std::uint64_t submitted_launches{};
  std::uint64_t emitted{};
  LeaseOwner reusable_lease{ops, lease_quarantine};
  for (;;) {
    ResultOwner page{ops};
    before("advance point metric cursor");
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    status = ops.cursor_next(ops.state, cursor.get(), capacity, page.output(),
                             nullptr, &diagnostic);
    if (status == CUGEO_GEOMETRY_CUDA_CAPACITY && page.get() == nullptr) {
      auto retry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_metric_cursor_info>();
      auto retry_diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      require_spatial(ops.cursor_info(ops.state, cursor.get(), &retry,
                                      &retry_diagnostic),
                      retry_diagnostic,
                      "inspect retryable point metric capacity");
      if (retry.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE ||
          retry.scanned_rows != previous_scanned ||
          retry.emitted_rows != emitted || capacity == 1) {
        throw_spatial_failure(status, diagnostic,
                              "terminal point metric capacity failure");
      }
      capacity = std::max<std::uint64_t>(1, capacity / 2);
      ++telemetry.capacity_retries;
      continue;
    }
    require_spatial(status, diagnostic, "advance point metric cursor");
    if (page.get() == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing point metric page");
    }
    auto page_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    require_spatial(ops.result_info(ops.state, page.get(), &page_info,
                                    &diagnostic),
                    diagnostic, "inspect point metric page");
    if (page_info.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS ||
        page_info.provider != provider || page_info.length > capacity ||
        page_info.capacity < page_info.length) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed point metric page");
    }
    ++telemetry.pages;
    emitted = checked_add(emitted, page_info.length, "point metric emitted rows");

    auto cursor_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_metric_cursor_info>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    require_spatial(ops.cursor_info(ops.state, cursor.get(), &cursor_info,
                                    &diagnostic),
                    diagnostic, "inspect point metric cursor");
    if ((cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
         cursor_info.state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) ||
        cursor_info.scanned_rows < previous_scanned ||
        cursor_info.scanned_rows > request.point_rows ||
        cursor_info.batches != telemetry.pages ||
        cursor_info.submitted_launches < submitted_launches ||
        cursor_info.emitted_rows != emitted ||
        (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
         cursor_info.scanned_rows == previous_scanned)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "malformed point metric cursor progress");
    }
    previous_scanned = cursor_info.scanned_rows;
    submitted_launches = cursor_info.submitted_launches;

    if (page_info.length != 0) {
      auto metric_view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_metric_result_view>();
      LeaseOwner lease{std::move(reusable_lease)};
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      status = ops.borrow_metrics(
          ops.state, page.get(),
          reinterpret_cast<CUstream>(execution_stream.get()), &metric_view,
          lease.output(), &diagnostic);
      require_spatial(status, diagnostic,
                      "borrow point metric page device data");
      if (lease.get() == nullptr ||
          metric_view.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS ||
          metric_view.provider != provider ||
          metric_view.length != page_info.length ||
          metric_view.capacity < metric_view.length ||
          metric_view.cuda_context != request.cuda_context ||
          metric_view.device_ordinal != request.device_ordinal ||
          metric_view.source_rows == nullptr || metric_view.distances == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "malformed point metric device lease");
      }
      sink(sink_state, PointMetricPage{metric_view.source_rows,
                                       metric_view.distances, metric_view.length});
      lease.release();
      reusable_lease = std::move(lease);
    }

    if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
      // Complete: every row scanned, or completed at creation with nothing
      // that can match (no present nonempty point, or a NULL/EMPTY literal).
      if (cursor_info.terminal_status != CUGEO_GEOMETRY_CUDA_SUCCESS ||
          !(cursor_info.scanned_rows == request.point_rows ||
            (cursor_info.scanned_rows == 0 && emitted == 0))) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "incomplete point metric cursor");
      }
      cursor.mark_done();
      break;
    }
  }
  telemetry.emitted_rows = emitted;
  telemetry.scanned_rows = previous_scanned;
  return telemetry;
}

}
