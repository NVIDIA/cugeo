// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "checked_gather.hpp"
#include "point_pair_metric.hpp"
#include "support/expect_status.hpp"

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <string_view>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cudf::detail;

namespace {

using cugeo::geometry::cudf::test::expect_status;

template <typename T>
T descriptor()
{
  T value{};
  value.struct_size = sizeof(T);
  return value;
}

void driver(CUresult status) { assert(status == CUDA_SUCCESS); }
void runtime(cudaError_t status) { assert(status == cudaSuccess); }
void spatial(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic)
{
  (void)diagnostic;
  assert(status == CUGEO_GEOMETRY_CUDA_SUCCESS);
}

class SpatialContext final {
 public:
  explicit SpatialContext(std::uint64_t output_rows,
                          std::uint64_t host_output_bytes = 8ULL << 20U)
  {
    auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = 128ULL << 20U;

    options.host_output_bytes = host_output_bytes;
    options.output_rows = output_rows;
    options.point_tile = 8;
    options.work_per_launch = 64;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    spatial(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &value_, &diagnostic), diagnostic);
  }
  SpatialContext(SpatialContext const&) = delete;
  SpatialContext& operator=(SpatialContext const&) = delete;
  ~SpatialContext() { cugeo_geometry_cuda_context_release(value_); }
  [[nodiscard]] cugeo_geometry_cuda_context* get() const noexcept { return value_; }

 private:
  cugeo_geometry_cuda_context* value_{};
};

class CurrentContext final {
 public:
  explicit CurrentContext(CUcontext context) : expected_(context)
  {
    driver(cuCtxPushCurrent(context));
  }
  CurrentContext(CurrentContext const&) = delete;
  CurrentContext& operator=(CurrentContext const&) = delete;
  ~CurrentContext()
  {
    CUcontext popped{};
    driver(cuCtxPopCurrent(&popped));
    assert(popped == expected_);
  }

 private:
  CUcontext expected_{};
};

class Geometry final {
 public:
  Geometry() = default;
  Geometry(Geometry const&) = delete;
  Geometry& operator=(Geometry const&) = delete;
  Geometry(Geometry&& other) noexcept
      : value_(std::exchange(other.value_, nullptr))
  {
  }
  ~Geometry() { cugeo_geometry_cuda_geometry_release(value_); }
  [[nodiscard]] cugeo_geometry_cuda_geometry* get() const noexcept { return value_; }
  [[nodiscard]] cugeo_geometry_cuda_geometry** output() noexcept { return &value_; }

 private:
  cugeo_geometry_cuda_geometry* value_{};
};

struct PointRow final {
  double x{};
  double y{};
  double z{};
  double m{};
  std::uint8_t state{CUGEO_GEOMETRY_CUDA_NONEMPTY};
  std::uint8_t dimension{CUGEO_GEOMETRY_CUDA_XY};
};

Geometry upload_points(cugeo_geometry_cuda_context* context,
                       std::vector<PointRow> const& rows, std::int32_t srid,
                       std::uint64_t identity)
{
  std::vector<double> coordinates;
  std::vector<std::uint8_t> states;
  std::vector<std::uint8_t> dimensions;
  coordinates.reserve(rows.size() * 4);
  states.reserve(rows.size());
  dimensions.reserve(rows.size());
  for (auto const& row : rows) {
    coordinates.insert(coordinates.end(), {row.x, row.y, row.z, row.m});
    states.push_back(row.state);
    dimensions.push_back(row.dimension);
  }
  auto input = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  input.kind = CUGEO_GEOMETRY_CUDA_POINT;
  input.rows = input.vertices = rows.size();
  input.coordinate_stride_bytes = 4 * sizeof(double);
  input.coordinates = coordinates.empty() ? nullptr : coordinates.data();
  input.coordinates_bytes = coordinates.size() * sizeof(double);
  input.states = states.empty() ? nullptr : states.data();
  input.states_bytes = states.size();
  input.dimensions = dimensions.empty() ? nullptr : dimensions.data();
  input.dimensions_bytes = dimensions.size();
  input.identity.hi = input.identity.assurance_hi = identity;
  input.identity.lo = input.identity.assurance_lo = identity + 1;
  input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  input.identity.srid = srid;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  Geometry output;
  spatial(cugeo_geometry_cuda_geometry_upload(context, &input, output.output(), &diagnostic),
          diagnostic);
  return output;
}

struct GatherLifetime final {
  CUcontext context{};
  int context_references{};
  int resource_references{};
  int context_depth{};
  CheckedGatherQuarantine* quarantined{};
};

struct LeaseQuarantine final {
  cugeo_geometry_cuda_device_lease* token{};
  cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease> ticket;
  std::size_t calls{};
};

void quarantine_lease(void* opaque, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept
{
  auto& value = *static_cast<LeaseQuarantine*>(opaque);
  assert(value.token == nullptr);
  value.token = ticket->value;
  value.ticket = std::move(ticket);
  ++value.calls;
}

struct Injection final {
  enum class Mode {
    none,
    capacity_retry,
    capacity_terminal,
    terminal_failure,
    malformed_view,
    malformed_row_id,
    negative_zero_distance,
    fail_lease,
    // Fails exactly the fail_at-th status-returning SDK call.
    fail_nth,
  };
  Mode mode{Mode::none};
  bool armed{true};
  std::size_t live_cursors{};
  std::size_t live_results{};
  std::size_t live_leases{};
  std::size_t cancel_calls{};
  std::uint64_t bad_row{std::numeric_limits<std::uint64_t>::max()};
  double negative_zero{-0.0};
  std::size_t calls{};
  std::size_t fail_at{};
  bool failed{};
  // Once the cursor is released, context memory reports these reserved host
  // bytes above the context's own.
  std::uint64_t host_surplus{};
  bool cursor_released{};
  // The kept control-mirror bytes of the last reading that reported a
  // surplus.
  std::uint64_t kept_beside_surplus{};
  // Every successful context-memory reading reports this many kept
  // control-mirror bytes above its reserved host bytes, and counts itself.
  std::uint64_t kept_surplus{};
  std::size_t kept_surplus_readings{};
};

bool fail_now(void* opaque)
{
  auto& value = *static_cast<Injection*>(opaque);
  if (value.mode != Injection::Mode::fail_nth ||
      value.calls++ != value.fail_at) {
    return false;
  }
  value.failed = true;
  return true;
}

PointPairMetricSpatialOps const& real_ops()
{
  return real_point_pair_metric_spatial_ops();
}

cugeo_geometry_cuda_status injected_context_memory(
    void* opaque, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_memory_info* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  if (fail_now(opaque)) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  auto const status =
      real_ops().context_memory(nullptr, context, output, diagnostic);
  auto& value = *static_cast<Injection*>(opaque);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && value.cursor_released) {
    output->host_reserved_bytes += value.host_surplus;
    output->host_reserved_peak_bytes += value.host_surplus;
    value.kept_beside_surplus = output->host_kept_bytes;
  }
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && value.kept_surplus != 0) {
    output->host_kept_bytes = output->host_reserved_bytes + value.kept_surplus;
    ++value.kept_surplus_readings;
  }
  return status;
}

cugeo_geometry_cuda_status injected_cursor_create(
    void* opaque, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* left,
    cugeo_geometry_cuda_geometry* right, cugeo_geometry_cuda_point_pair_metric_request const* request,
    cugeo_geometry_cuda_point_pair_metric_cursor** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  if (fail_now(opaque)) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  auto const status = real_ops().cursor_create(
      nullptr, context, left, right, request, output, stats, diagnostic);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && output != nullptr && *output != nullptr) {
    ++static_cast<Injection*>(opaque)->live_cursors;
  }
  return status;
}

void injected_cursor_release(void* opaque,
                             cugeo_geometry_cuda_point_pair_metric_cursor* cursor) noexcept
{
  real_ops().cursor_release(nullptr, cursor);
  auto& value = *static_cast<Injection*>(opaque);
  assert(value.live_cursors != 0);
  --value.live_cursors;
  value.cursor_released = true;
}

cugeo_geometry_cuda_status injected_cursor_next(
    void* opaque, cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
    std::uint64_t capacity, cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto& value = *static_cast<Injection*>(opaque);
  if ((value.mode == Injection::Mode::capacity_retry && capacity > 1) ||
      value.mode == Injection::Mode::capacity_terminal) {
    if (output != nullptr) *output = nullptr;
    return CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  if ((value.mode == Injection::Mode::terminal_failure && value.armed) ||
      fail_now(opaque)) {
    value.armed = false;
    if (output != nullptr) *output = nullptr;
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  auto const status = real_ops().cursor_next(
      nullptr, cursor, capacity, output, stats, diagnostic);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && output != nullptr && *output != nullptr) {
    ++value.live_results;
  }
  return status;
}

cugeo_geometry_cuda_status injected_cursor_cancel(
    void* opaque, cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  ++static_cast<Injection*>(opaque)->cancel_calls;
  return real_ops().cursor_cancel(nullptr, cursor, diagnostic);
}

cugeo_geometry_cuda_status injected_cursor_info(
    void* opaque, cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
    cugeo_geometry_cuda_point_pair_metric_cursor_info* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  if (fail_now(opaque)) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  return real_ops().cursor_info(nullptr, cursor, output, diagnostic);
}

cugeo_geometry_cuda_status injected_cursor_telemetry(
    void* opaque, cugeo_geometry_cuda_point_pair_metric_cursor* cursor,
    cugeo_geometry_cuda_point_pair_metric_cursor_telemetry* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  if (fail_now(opaque)) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  return real_ops().cursor_telemetry(nullptr, cursor, output, diagnostic);
}

void injected_result_release(void* opaque, cugeo_geometry_cuda_result* result) noexcept
{
  real_ops().result_release(nullptr, result);
  auto& value = *static_cast<Injection*>(opaque);
  assert(value.live_results != 0);
  --value.live_results;
}

cugeo_geometry_cuda_status injected_result_info(void* opaque, cugeo_geometry_cuda_result* result,
                                  cugeo_geometry_cuda_result_info* output,
                                  cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  if (fail_now(opaque)) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  return real_ops().result_info(nullptr, result, output, diagnostic);
}

cugeo_geometry_cuda_status injected_borrow_metrics(
    void* opaque, cugeo_geometry_cuda_result* result, CUstream stream,
    cugeo_geometry_cuda_cuda_point_pair_metric_result_view* output,
    cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  if (fail_now(opaque)) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  auto const status = real_ops().borrow_metrics(
      nullptr, result, stream, output, lease, diagnostic);
  auto& value = *static_cast<Injection*>(opaque);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && lease != nullptr && *lease != nullptr) {
    ++value.live_leases;
    if (value.mode == Injection::Mode::malformed_view && value.armed) {
      ++output->length;
      value.armed = false;
    } else if (value.mode == Injection::Mode::malformed_row_id &&
               value.armed && output->length != 0) {
      auto* target = const_cast<std::uint64_t*>(output->source_rows);
      if (cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(target),
                            &value.bad_row, sizeof(value.bad_row), stream) !=
          CUDA_SUCCESS) {
        return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
      }
      value.armed = false;
    } else if (value.mode == Injection::Mode::negative_zero_distance &&
               value.armed && output->length != 0) {
      auto* target = const_cast<double*>(output->distances);
      if (cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(target),
                            &value.negative_zero,
                            sizeof(value.negative_zero), stream) !=
          CUDA_SUCCESS) {
        return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
      }
      value.armed = false;
    }
  }
  return status;
}

cugeo_geometry_cuda_status injected_lease_release(void* opaque, cugeo_geometry_cuda_device_lease* lease,
                                    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto& value = *static_cast<Injection*>(opaque);
  if ((value.mode == Injection::Mode::fail_lease && value.armed) ||
      fail_now(opaque)) {
    value.armed = false;
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  auto const status = real_ops().lease_release(nullptr, lease, diagnostic);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
    assert(value.live_leases != 0);
    --value.live_leases;
  }
  return status;
}

PointPairMetricSpatialOps injected_ops(Injection& value)
{
  return {injected_context_memory,
          injected_cursor_create,
          injected_cursor_release,
          injected_cursor_next,
          injected_cursor_cancel,
          injected_cursor_info,
          injected_cursor_telemetry,
          injected_result_release,
          injected_result_info,
          injected_borrow_metrics,
          injected_lease_release,
          &value};
}

struct Case final {
  std::vector<PointRow> left;
  std::vector<PointRow> right;
  std::vector<std::int64_t> keys;
  std::vector<bool> key_validity;
  std::vector<std::int64_t> reported;
  std::vector<bool> reported_validity;
  std::int32_t left_srid{};
  std::int32_t right_srid{};
  std::uint64_t page_capacity{4};
  std::uint64_t limit{100};
  double line_divisor{1.0};
  bool line_nullable{};
  bool expect_negative_zero_line{};
  bool collect_timing{};
  std::uint64_t provider_output_rows{64};
};

struct Environment final {
  explicit Environment(std::uint64_t output_rows,
                       std::uint64_t host_output_bytes = 8ULL << 20U)
      : spatial_context(output_rows, host_output_bytes)
  {
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    spatial(cugeo_geometry_cuda_context_cuda_identity(spatial_context.get(), &cuda_context,
                                        &device, &diagnostic),
            diagnostic);
    current.emplace(cuda_context);
    stream.emplace(rmm::cuda_stream::flags::non_blocking);
    resource.emplace();
    lifetime.context = cuda_context;
  }

  SpatialContext spatial_context;
  CUcontext cuda_context{};
  std::int32_t device{};
  std::optional<CurrentContext> current;
  std::optional<rmm::cuda_stream> stream;
  std::optional<rmm::mr::cuda_memory_resource> resource;
  GatherLifetime lifetime;
  LeaseQuarantine lease_quarantine;
};

bool valid(::cudf::column_view const& column, std::size_t row,
           ::cuda::stream_ref stream)
{
  if (!column.nullable()) return true;
  ::cudf::bitmask_type word{};
  constexpr auto bits = sizeof(word) * 8U;
  runtime(cudaMemcpyAsync(
      &word, column.null_mask() + row / bits, sizeof(word),
      cudaMemcpyDeviceToHost, stream.get()));
  runtime(cudaStreamSynchronize(stream.get()));
  return (word & (::cudf::bitmask_type{1}
                  << static_cast<unsigned>(row % bits))) != 0;
}

template <typename T>
std::vector<T> copy_values(::cudf::column_view const& column,
                           ::cuda::stream_ref stream)
{
  std::vector<T> output(static_cast<std::size_t>(column.size()));
  if (!output.empty()) {
    runtime(cudaMemcpyAsync(output.data(), column.data<T>(),
                            output.size() * sizeof(T), cudaMemcpyDeviceToHost,
                            stream.get()));
  }
  runtime(cudaStreamSynchronize(stream.get()));
  return output;
}

struct ExpectedRow final {
  std::size_t source{};
  std::optional<std::int64_t> key;
  std::optional<std::int64_t> reported;
  std::optional<double> line;
  std::optional<double> ratio;
};

void physical_union_reconciliation()
{
  constexpr std::uint64_t page = 2ULL << 20U;
  auto overlap = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  overlap.runtime_baseline = 9 * page;
  overlap.retained_bytes = page;
  overlap.scratch_bytes = page;
  overlap.planned_peak = overlap.runtime_baseline;
  overlap.context_owned_device_bytes = page;
  assert(point_pair_metric_logical_pin_upper_bytes(overlap) == 2 * page);
  assert(point_pair_metric_physical_union_peak_bytes(0, page, overlap) ==
         page);

  auto shared_existing = overlap;
  shared_existing.context_owned_device_bytes = page;
  assert(point_pair_metric_physical_union_peak_bytes(
             page, page, shared_existing) == 0);

  auto allocated_before_plan = overlap;
  allocated_before_plan.context_owned_device_bytes = page;
  assert(point_pair_metric_physical_union_peak_bytes(
             0, 0, allocated_before_plan) == page);

  auto disjoint_transient = overlap;
  disjoint_transient.planned_peak = disjoint_transient.runtime_baseline +
                                    2 * page;
  assert(point_pair_metric_physical_union_peak_bytes(
             0, page, disjoint_transient) == 3 * page);

  auto malformed_plan = overlap;
  malformed_plan.planned_peak = malformed_plan.runtime_baseline - 1;
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)point_pair_metric_physical_union_peak_bytes(
        0, page, malformed_plan);
  });
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)point_pair_metric_physical_union_peak_bytes(
        page, page - 1, overlap);
  });
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)point_pair_metric_physical_union_peak_bytes(
        page + 1, page, overlap);
  });
  auto physical_overflow = overlap;
  physical_overflow.runtime_baseline = 0;
  physical_overflow.planned_peak =
      std::numeric_limits<std::uint64_t>::max();
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    (void)point_pair_metric_physical_union_peak_bytes(
        0, page, physical_overflow);
  });
  expect_status(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, [] {
    auto logical_overflow = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    logical_overflow.retained_bytes =
        std::numeric_limits<std::uint64_t>::max();
    logical_overflow.scratch_bytes = 1;
    (void)point_pair_metric_logical_pin_upper_bytes(logical_overflow);
  });
}

#include "live_point_pair_metric_driver.inc"

}

int main()
{
  driver(cuInit(0));
  physical_union_reconciliation();
  driver_column_null_empty_and_single_row_pages();
  driver_column_dense_sub_range();
  driver_srid_rules();
  driver_capacity_halving();
  driver_failure_at_every_sdk_call();
  driver_refuses_progress_after_a_failure();
  driver_reconciles_beside_kept_mirror_blocks();
  driver_refuses_host_bytes_beside_kept_mirror_blocks();
  driver_refuses_kept_bytes_beyond_reserved_bytes();
}
