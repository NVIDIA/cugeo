// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "point_metric_pages.hpp"
#include "support/expect_status.hpp"

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <rmm/cuda_stream.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cudf::detail;

namespace {

using cugeo::geometry::cudf::test::expect_status;

void driver(CUresult status) { assert(status == CUDA_SUCCESS); }
void runtime(cudaError_t status) { assert(status == cudaSuccess); }
void spatial(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic)
{
  (void)diagnostic;
  assert(status == CUGEO_GEOMETRY_CUDA_SUCCESS);
}

class SpatialContext final {
 public:
  explicit SpatialContext(std::uint64_t output_rows)
  {
    auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = 128ULL << 20U;

    options.host_output_bytes = 8ULL << 20U;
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

Geometry upload_points(cugeo_geometry_cuda_context* context,
                       std::vector<std::array<double, 2>> const& xy,
                       std::vector<std::uint8_t> const& states)
{
  assert(xy.size() == states.size());
  std::vector<double> coordinates;
  coordinates.reserve(xy.size() * 4);
  for (auto const& point : xy) {
    coordinates.insert(coordinates.end(), {point[0], point[1], 0.0, 0.0});
  }
  std::vector<std::uint8_t> dimensions(xy.size(), CUGEO_GEOMETRY_CUDA_XY);
  auto input = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  input.kind = CUGEO_GEOMETRY_CUDA_POINT;
  input.rows = xy.size();
  input.vertices = xy.size();
  input.coordinate_stride_bytes = 4 * sizeof(double);
  input.coordinates = coordinates.empty() ? nullptr : coordinates.data();
  input.coordinates_bytes = coordinates.size() * sizeof(double);
  input.states = states.empty() ? nullptr : states.data();
  input.states_bytes = states.size();
  input.dimensions = dimensions.empty() ? nullptr : dimensions.data();
  input.dimensions_bytes = dimensions.size();
  input.identity.hi = input.identity.assurance_hi = 101;
  input.identity.lo = input.identity.assurance_lo = 102;
  input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  input.identity.srid = 0;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  Geometry result;
  spatial(cugeo_geometry_cuda_geometry_upload(context, &input, result.output(), &diagnostic),
          diagnostic);
  return result;
}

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
    terminal_capacity,
    advancing_capacity,
    malformed_metric_view,
    foreign_metric_view,
    no_progress,
    fail_provider_info,
    fail_lease
  };
  Mode mode{Mode::none};
  bool armed{true};
  std::size_t live_cursors{};
  std::size_t live_results{};
  std::size_t live_leases{};
  std::size_t cancel_calls{};
  cugeo_geometry_cuda_result* leased_result{};
  bool release_attempted{};
};

PointMetricSpatialOps const& real_ops()
{
  return real_point_metric_spatial_ops();
}

cugeo_geometry_cuda_status injected_context_memory(
    void*, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_memory_info* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return real_ops().context_memory(nullptr, context, output, diagnostic);
}

cugeo_geometry_cuda_status injected_cursor_create(
    void* opaque, cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
    cugeo_geometry_cuda_geometry* literal, cugeo_geometry_cuda_point_metric_filter_request const* request,
    cugeo_geometry_cuda_point_metric_cursor** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto const status = real_ops().cursor_create(
      nullptr, context, points, literal, request, output, stats, diagnostic);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && output != nullptr && *output != nullptr) {
    ++static_cast<Injection*>(opaque)->live_cursors;
  }
  return status;
}

void injected_cursor_release(void* opaque,
                             cugeo_geometry_cuda_point_metric_cursor* cursor) noexcept
{
  real_ops().cursor_release(nullptr, cursor);
  auto& value = *static_cast<Injection*>(opaque);
  assert(value.live_cursors != 0);
  --value.live_cursors;
}

cugeo_geometry_cuda_status injected_cursor_next(
    void* opaque, cugeo_geometry_cuda_point_metric_cursor* cursor, std::uint64_t capacity,
    cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto& value = *static_cast<Injection*>(opaque);
  if ((value.mode == Injection::Mode::capacity_retry && capacity > 1) ||
      value.mode == Injection::Mode::terminal_capacity) {
    if (output != nullptr) *output = nullptr;
    return CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  if (value.mode == Injection::Mode::advancing_capacity && value.armed) {
    value.armed = false;
    cugeo_geometry_cuda_result* advanced{};
    auto const status = real_ops().cursor_next(
        nullptr, cursor, capacity, &advanced, stats, diagnostic);
    if (advanced != nullptr) real_ops().result_release(nullptr, advanced);
    if (output != nullptr) *output = nullptr;
    return status == CUGEO_GEOMETRY_CUDA_SUCCESS ? CUGEO_GEOMETRY_CUDA_CAPACITY : status;
  }
  auto const status = real_ops().cursor_next(
      nullptr, cursor, capacity, output, stats, diagnostic);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && output != nullptr && *output != nullptr) {
    ++value.live_results;
  }
  return status;
}

cugeo_geometry_cuda_status injected_cursor_cancel(void* opaque,
                                    cugeo_geometry_cuda_point_metric_cursor* cursor,
                                    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  ++static_cast<Injection*>(opaque)->cancel_calls;
  return real_ops().cursor_cancel(nullptr, cursor, diagnostic);
}

cugeo_geometry_cuda_status injected_cursor_info(
    void* opaque, cugeo_geometry_cuda_point_metric_cursor* cursor,
    cugeo_geometry_cuda_point_metric_cursor_info* output,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto const status =
      real_ops().cursor_info(nullptr, cursor, output, diagnostic);
  auto& value = *static_cast<Injection*>(opaque);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS &&
      value.mode == Injection::Mode::fail_provider_info && value.armed) {
    value.armed = false;
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && value.mode == Injection::Mode::no_progress &&
      value.armed && output->state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
    output->scanned_rows = 0;
    value.armed = false;
  }
  return status;
}

void injected_result_release(void* opaque, cugeo_geometry_cuda_result* result) noexcept
{
  auto& value = *static_cast<Injection*>(opaque);
  if (result == value.leased_result) {
    assert(value.release_attempted);
    value.leased_result = nullptr;
  }
  real_ops().result_release(nullptr, result);
  assert(value.live_results != 0);
  --value.live_results;
}

cugeo_geometry_cuda_status injected_result_info(void*, cugeo_geometry_cuda_result* result,
                                  cugeo_geometry_cuda_result_info* output,
                                  cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  return real_ops().result_info(nullptr, result, output, diagnostic);
}

cugeo_geometry_cuda_status injected_borrow_metrics(
    void* opaque, cugeo_geometry_cuda_result* result, CUstream stream,
    cugeo_geometry_cuda_cuda_point_metric_result_view* output, cugeo_geometry_cuda_device_lease** lease,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto const status = real_ops().borrow_metrics(
      nullptr, result, stream, output, lease, diagnostic);
  auto& value = *static_cast<Injection*>(opaque);
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && lease != nullptr && *lease != nullptr) {
    ++value.live_leases;
    value.leased_result = result;
    value.release_attempted = false;
    // A view one row short of its page: only the page length check sees it.
    if (value.mode == Injection::Mode::malformed_metric_view && value.armed) {
      --output->length;
      value.armed = false;
    }
    if (value.mode == Injection::Mode::foreign_metric_view && value.armed) {
      output->cuda_context = nullptr;
      value.armed = false;
    }
  }
  return status;
}

cugeo_geometry_cuda_status injected_lease_release(void* opaque, cugeo_geometry_cuda_device_lease* lease,
                                    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept
{
  auto& value = *static_cast<Injection*>(opaque);
  value.release_attempted = true;
  if (value.mode == Injection::Mode::fail_lease && value.armed) {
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

PointMetricSpatialOps injected_ops(Injection& value)
{
  return {injected_context_memory,
          injected_cursor_create,
          injected_cursor_release,
          injected_cursor_next,
          injected_cursor_cancel,
          injected_cursor_info,
          injected_result_release,
          injected_result_info,
          injected_borrow_metrics,
          injected_lease_release,
          &value};
}

struct Collected final {
  ::cuda::stream_ref stream;
  std::vector<std::pair<std::uint64_t, double>> rows;
};
void collect(void* opaque, PointMetricPage const& page)
{
  auto& out = *static_cast<Collected*>(opaque);
  std::vector<std::uint64_t> rows(page.length);
  std::vector<double> distances(page.length);
  runtime(cudaMemcpyAsync(rows.data(), page.source_rows,
                          page.length * sizeof(rows[0]), cudaMemcpyDeviceToHost,
                          out.stream.get()));
  runtime(cudaMemcpyAsync(distances.data(), page.distances,
                          page.length * sizeof(distances[0]), cudaMemcpyDeviceToHost,
                          out.stream.get()));
  runtime(cudaStreamSynchronize(out.stream.get()));
  for (std::size_t i = 0; i < rows.size(); ++i) {
    out.rows.emplace_back(rows[i], distances[i]);
  }
}
void run_tests()
{
  SpatialContext context(8);
  CUcontext cuda_context{};
  std::int32_t device{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  spatial(cugeo_geometry_cuda_context_cuda_identity(context.get(), &cuda_context, &device,
                                      &diagnostic), diagnostic);
  CurrentContext current(cuda_context);
  rmm::cuda_stream stream(rmm::cuda_stream::flags::non_blocking);
  auto points = upload_points(context.get(), {{1, 0}, {2, 0}, {3, 0}, {4, 0}},
      {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY});
  auto literal = upload_points(context.get(), {{0,0}}, {CUGEO_GEOMETRY_CUDA_NONEMPTY});
  PointMetricPageScanRequest request{context.get(), points.get(), literal.get(), 0, 4, 4,
      std::bit_cast<std::uint64_t>(4.0), false, cuda_context, device};
  for (auto mode : {Injection::Mode::capacity_retry, Injection::Mode::terminal_capacity,
                    Injection::Mode::advancing_capacity, Injection::Mode::malformed_metric_view,
                    Injection::Mode::foreign_metric_view, Injection::Mode::no_progress, Injection::Mode::fail_provider_info,
                    Injection::Mode::fail_lease}) {
    request.page_capacity = mode == Injection::Mode::capacity_retry ? 4 : 2;
    Injection injection{mode};
    auto ops = injected_ops(injection);
    LeaseQuarantine quarantine;
    Collected output{::cuda::stream_ref{stream}, {}};
    auto run = [&] { return scan_point_metric_pages(request, output.stream,
        {quarantine_lease, &quarantine}, collect, &output, nullptr, nullptr, ops); };
    if (mode == Injection::Mode::capacity_retry) {
      auto telemetry = run();
      std::sort(output.rows.begin(), output.rows.end());
      assert((output.rows == std::vector<std::pair<std::uint64_t, double>>{{0,1},{1,2},{2,3},{3,4}}));
      assert(telemetry.capacity_retries == 2 && telemetry.emitted_rows == 4);
    } else {
      auto status = mode == Injection::Mode::terminal_capacity || mode == Injection::Mode::advancing_capacity
          ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
      expect_status(status, [&] { (void)run(); });
      assert(injection.cancel_calls != 0);
    }
    assert(injection.live_cursors == 0 && injection.live_results == 0);
    if (mode == Injection::Mode::fail_lease) {
      assert(injection.live_leases == 1 && quarantine.calls == 1 && quarantine.token != nullptr);
      diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      spatial(real_ops().lease_release(nullptr, quarantine.token, &diagnostic), diagnostic);
      quarantine.ticket.reset();
      --injection.live_leases;
    }
    assert(injection.live_leases == 0);
  }
}
}
int main()
{
  driver(cuInit(0));
  run_tests();
}
