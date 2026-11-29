// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <sample_data.h>

#include <cudf/column/column.hpp>
#include <cudf/unary.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
using Stats = rmm::mr::statistics_resource_adaptor;
using Pair = std::pair<std::int64_t, std::int64_t>;

void require(bool value, char const* message)
{
  if (!value) { throw std::runtime_error(message); }
}

void check(cudaError_t status)
{
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

void check_driver(CUresult status)
{
  if (status != CUDA_SUCCESS) {
    throw std::runtime_error("CUDA driver status " + std::to_string(status));
  }
}

template <typename T>
T descriptor()
{
  T value{};
  value.struct_size = sizeof(T);
  return value;
}

void check_spatial(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic)
{
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) { throw cugeo::geometry::cuda::error{status, diagnostic}; }
}

std::string status_name(cugeo_geometry_cuda_status status)
{
  switch (status) {
    case CUGEO_GEOMETRY_CUDA_SUCCESS: return "CUGEO_GEOMETRY_CUDA_SUCCESS";
    case CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR: return "CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR";
    case CUGEO_GEOMETRY_CUDA_CAPACITY: return "CUGEO_GEOMETRY_CUDA_CAPACITY";
    case CUGEO_GEOMETRY_CUDA_DEVICE_ERROR: return "CUGEO_GEOMETRY_CUDA_DEVICE_ERROR";
    case CUGEO_GEOMETRY_CUDA_CANCELLED: return "CUGEO_GEOMETRY_CUDA_CANCELLED";
    default: return "CUGEO_GEOMETRY_CUDA_STATUS_" + std::to_string(status);
  }
}

struct ProcessResource {
  Any previous;

  explicit ProcessResource(Stats const& resource)
    : previous{rmm::mr::set_current_device_resource(Any{resource})}
  {
  }

  ~ProcessResource() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

struct CurrentContext {
  CUcontext previous{};

  explicit CurrentContext(CUcontext context)
  {
    check_driver(cuCtxGetCurrent(&previous));
    check_driver(cuCtxSetCurrent(context));
  }

  ~CurrentContext()
  {
    if (cuCtxSetCurrent(previous) != CUDA_SUCCESS) { std::terminate(); }
  }
};

struct Lease {
  cugeo_geometry_cuda_device_lease* value{};

  Lease() = default;
  Lease(Lease const&) = delete;
  Lease& operator=(Lease const&) = delete;

  cugeo_geometry_cuda_status release(cugeo_geometry_cuda_diagnostic& diagnostic)
  {
    if (value == nullptr) { return CUGEO_GEOMETRY_CUDA_SUCCESS; }
    auto const status = cugeo_geometry_cuda_device_lease_release(value, &diagnostic);
    if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) { value = nullptr; }
    return status;
  }

  ~Lease()
  {
    if (value == nullptr) { return; }
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    if (release(diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS) { std::terminate(); }
  }
};

struct Fixture {
  sample_data data{};
  cugeo::geometry::cuda::context context;
  cugeo::geometry::cuda::geometry points;
  cugeo::geometry::cuda::geometry regions;
  cugeo::geometry::cuda::index index;
  cugeo_geometry_cuda_prepared_request request{};
  CUcontext cuda_context{};
  int32_t ordinal{-1};

  explicit Fixture(cugeo_geometry_cuda_context_options options = sample_options())
  {
    sample_initialize(&data);
    context = cugeo::geometry::cuda::create_context(options);
    points = cugeo::geometry::cuda::upload(context, data.point_desc);
    regions = cugeo::geometry::cuda::upload(context, data.region_desc);
    auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
    keys.rows = 2;
    keys.values = data.keys;
    keys.validity = data.key_validity;
    keys.version_hi = 71;
    keys.version_lo = 93;
    index = cugeo::geometry::cuda::prepare(context, regions, keys);
    auto const metadata = cugeo::geometry::cuda::info(index);
    request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    request.left_count = 7;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check_spatial(cugeo_geometry_cuda_context_cuda_identity(
                    context.get(), &cuda_context, &ordinal, &diagnostic),
                  diagnostic);
    require(cuda_context != nullptr && ordinal == 0, "unexpected spatial CUDA identity");
  }

  cugeo::geometry::cuda::pair_cursor cursor() const
  {
    cugeo_geometry_cuda_pair_cursor* raw = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check_spatial(cugeo_geometry_cuda_pair_cursor_create(context.get(),
                                           points.get(),
                                           index.get(),
                                           &request,
                                           &raw,
                                           nullptr,
                                           &diagnostic),
                  diagnostic);
    return cugeo::geometry::cuda::pair_cursor{raw};
  }

  cugeo_geometry_cuda_memory_info memory() const
  {
    auto result = descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check_spatial(cugeo_geometry_cuda_context_get_memory_info(context.get(), &result, &diagnostic),
                  diagnostic);
    return result;
  }
};

struct ManyPointFixture {
  sample_data base{};
  std::vector<double> coordinates;
  std::vector<std::uint8_t> states;
  std::vector<std::uint8_t> dimensions;
  cugeo::geometry::cuda::context context;
  cugeo::geometry::cuda::geometry points;
  cugeo::geometry::cuda::geometry regions;
  cugeo::geometry::cuda::index index;
  cugeo_geometry_cuda_prepared_request request{};

  ManyPointFixture()
    : coordinates(100 * 4, 9.0), states(100, CUGEO_GEOMETRY_CUDA_NONEMPTY), dimensions(100, CUGEO_GEOMETRY_CUDA_XY)
  {
    sample_initialize(&base);
    auto options = sample_options();
    options.point_tile = 1;
    options.work_per_launch = 1;
    context = cugeo::geometry::cuda::create_context(options);
    auto point_desc = base.point_desc;
    point_desc.rows = 100;
    point_desc.vertices = 100;
    point_desc.coordinates = coordinates.data();
    point_desc.coordinates_bytes = coordinates.size() * sizeof(double);
    point_desc.states = states.data();
    point_desc.states_bytes = states.size();
    point_desc.dimensions = dimensions.data();
    point_desc.dimensions_bytes = dimensions.size();
    point_desc.identity.hi = 101;
    point_desc.identity.assurance_hi = 101;
    points = cugeo::geometry::cuda::upload(context, point_desc);
    regions = cugeo::geometry::cuda::upload(context, base.region_desc);
    auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
    keys.rows = 2;
    keys.values = base.keys;
    keys.validity = base.key_validity;
    index = cugeo::geometry::cuda::prepare(context, regions, keys);
    auto const metadata = cugeo::geometry::cuda::info(index);
    request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    request.left_count = 100;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
  }

  cugeo::geometry::cuda::pair_cursor cursor() const
  {
    return cugeo::geometry::cuda::create_cursor(context, points, index, request);
  }

  cugeo_geometry_cuda_memory_info memory() const
  {
    auto result = descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check_spatial(cugeo_geometry_cuda_context_get_memory_info(context.get(), &result, &diagnostic),
                  diagnostic);
    return result;
  }
};

std::vector<Pair> expected_pairs(sample_data const& data)
{
  std::vector<Pair> result;
  for (std::int64_t point = 0; point < 7; ++point) {
    for (std::int64_t region = 0; region < 2; ++region) {
      if (data.point_states[point] != CUGEO_GEOMETRY_CUDA_NONEMPTY ||
          data.states[region] != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        continue;
      }
      auto const x = data.points[4 * point];
      auto const y = data.points[4 * point + 1];
      auto const low = static_cast<double>(region);
      auto const high = low + 2.0;
      if (x >= low && x <= high && y >= low && y <= high) {
        result.emplace_back(point, region);
      }
    }
  }
  std::sort(result.begin(), result.end());
  return result;
}

struct BatchColumns {
  std::unique_ptr<::cudf::column> left;
  std::unique_ptr<::cudf::column> right;
  std::vector<Pair> host;
};

BatchColumns consume(cugeo_geometry_cuda_result* batch,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr)
{
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  auto view = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
  Lease lease;
  check_spatial(cugeo_geometry_cuda_result_borrow_rows_device(batch,
                                                reinterpret_cast<CUstream>(stream.get()),
                                                &view,
                                                &lease.value,
                                                &diagnostic),
                diagnostic);
  require(view.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS && view.cuda_context != nullptr,
          "malformed pair lease");
  require(view.length <= view.capacity &&
            (view.length == 0 || (view.left_rows != nullptr && view.right_rows != nullptr)),
          "malformed pair extent");
  require(view.length <= static_cast<std::uint64_t>(
                           std::numeric_limits<::cudf::size_type>::max()),
          "pair batch exceeds libcudf row width");
  auto const rows = static_cast<::cudf::size_type>(view.length);
  ::cudf::column_view left_view{
    ::cudf::data_type{::cudf::type_id::UINT64}, rows, view.left_rows, nullptr, 0};
  ::cudf::column_view right_view{
    ::cudf::data_type{::cudf::type_id::UINT64}, rows, view.right_rows, nullptr, 0};
  BatchColumns result;
  result.left = ::cudf::cast(left_view, ::cudf::data_type{::cudf::type_id::INT64}, stream, mr);
  result.right = ::cudf::cast(right_view, ::cudf::data_type{::cudf::type_id::INT64}, stream, mr);
  check_spatial(lease.release(diagnostic), diagnostic);
  result.host.resize(view.length);
  if (view.length != 0) {
    std::vector<std::int64_t> left(view.length);
    std::vector<std::int64_t> right(view.length);
    check(cudaMemcpyAsync(left.data(),
                          result.left->view().data<std::int64_t>(),
                          left.size() * sizeof(std::int64_t),
                          cudaMemcpyDeviceToHost,
                          stream.get()));
    check(cudaMemcpyAsync(right.data(),
                          result.right->view().data<std::int64_t>(),
                          right.size() * sizeof(std::int64_t),
                          cudaMemcpyDeviceToHost,
                          stream.get()));
    stream.sync();
    for (std::size_t index = 0; index < left.size(); ++index) {
      result.host[index] = {left[index], right[index]};
    }
  }
  return result;
}

struct Gate {
  std::string state{"active"};
  std::string error{"none"};
  std::vector<Pair> staged;
  std::optional<std::vector<Pair>> published;

  void append(std::vector<Pair> const& rows)
  {
    require(state == "active" && !published, "append after terminal gate state");
    staged.insert(staged.end(), rows.begin(), rows.end());
  }

  void fail(std::string category)
  {
    require(state == "active" && !published, "repeated gate failure");
    state = "failed";
    error = std::move(category);
    staged.clear();
  }

  void publish()
  {
    require(state == "active" && !published, "invalid result publication");
    std::sort(staged.begin(), staged.end());
    published = std::move(staged);
    state = "succeeded";
  }
};

struct CaseResult {
  std::string name;
  std::string expected_error{"none"};
  std::string error{"none"};
  std::string terminal_state{"none"};
  std::string spatial_status{"CUGEO_GEOMETRY_CUDA_SUCCESS"};
  std::string diagnostic;
  std::uint64_t batches{};
  std::uint64_t rows{};
  bool publication{};
  std::uint64_t published_rows{};
  bool lease_wait_proved{};
  bool spatial_retired{};
  std::int64_t allocated_bytes{};
  std::int64_t allocations{};
  std::int64_t live_bytes{};
  std::int64_t live_allocations{};
  std::size_t charged_bytes{};
  std::int64_t unexpected_current_bytes{};
  std::int64_t unexpected_current_allocations{};
  bool passed{};
};

template <typename Action>
CaseResult run_case(std::string name,
                    std::string expected_error,
                    Stats const& current,
                    Action&& action)
{
  CaseResult result;
  result.name = std::move(name);
  result.expected_error = std::move(expected_error);
  Stats query{Any{rmm::mr::cuda_memory_resource{}}};
  rmm::mr::limiting_resource_adaptor limit{Any{query}, std::size_t{1048576}, 256};
  auto const current_bytes_before = current.get_bytes_counter().total;
  auto const current_allocations_before = current.get_allocations_counter().total;
  try {
    action(result, query, limit);
  } catch (std::exception const&) {
    result.error = "unexpected_exception";
  } catch (...) {
    result.error = "unknown_exception";
  }
  auto const bytes = query.get_bytes_counter();
  auto const allocations = query.get_allocations_counter();
  result.allocated_bytes = bytes.total;
  result.allocations = allocations.total;
  result.live_bytes = bytes.value;
  result.live_allocations = allocations.value;
  result.charged_bytes = limit.get_allocated_bytes();
  result.unexpected_current_bytes =
    current.get_bytes_counter().total - current_bytes_before;
  result.unexpected_current_allocations =
    current.get_allocations_counter().total - current_allocations_before;
  result.passed = result.passed && result.error == result.expected_error &&
                  result.live_bytes == 0 && result.live_allocations == 0 &&
                  result.charged_bytes == 0 && result.unexpected_current_bytes == 0 &&
                  result.unexpected_current_allocations == 0;
  return result;
}

bool same_memory(cugeo_geometry_cuda_memory_info const& left, cugeo_geometry_cuda_memory_info const& right)
{
  return left.owned_device_bytes == right.owned_device_bytes &&
         left.host_reserved_bytes == right.host_reserved_bytes;
}

void cancel_and_drain(cugeo::geometry::cuda::pair_cursor const& cursor,
                      cugeo_geometry_cuda_status expected,
                      std::string const& expected_diagnostic)
{
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  check_spatial(cugeo_geometry_cuda_pair_cursor_cancel(cursor.get(), &diagnostic), diagnostic);
  cugeo_geometry_cuda_result* output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
  diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const status = cugeo_geometry_cuda_pair_cursor_next(
    cursor.get(), 1, &output, nullptr, &diagnostic);
  require(status == expected && output == nullptr, "cancel drain status or publication");
  require(diagnostic.message == expected_diagnostic, "cancel drain diagnostic");
}

void print_case(CaseResult const& result)
{
  std::cout << "{\"kind\":\"case\",\"case\":" << std::quoted(result.name)
            << ",\"expected_error\":" << std::quoted(result.expected_error)
            << ",\"error\":" << std::quoted(result.error)
            << ",\"terminal_state\":" << std::quoted(result.terminal_state)
            << ",\"spatial_status\":" << std::quoted(result.spatial_status)
            << ",\"diagnostic\":" << std::quoted(result.diagnostic)
            << ",\"batches\":" << result.batches << ",\"rows\":" << result.rows
            << ",\"publication\":" << (result.publication ? "true" : "false")
            << ",\"published_rows\":" << result.published_rows
            << ",\"lease_wait_proved\":"
            << (result.lease_wait_proved ? "true" : "false")
            << ",\"spatial_retired\":" << (result.spatial_retired ? "true" : "false")
            << ",\"allocated_bytes\":" << result.allocated_bytes
            << ",\"allocations\":" << result.allocations
            << ",\"live_bytes\":" << result.live_bytes
            << ",\"live_allocations\":" << result.live_allocations
            << ",\"charged_bytes\":" << result.charged_bytes
            << ",\"unexpected_current_bytes\":" << result.unexpected_current_bytes
            << ",\"unexpected_current_allocations\":"
            << result.unexpected_current_allocations
            << ",\"passed\":" << (result.passed ? "true" : "false") << "}\n";
}
}  // namespace

int main()
{
  try {
    check(cudaSetDevice(0));
    Stats current{Any{rmm::mr::cuda_memory_resource{}}};
    ProcessResource process_resource{current};
    std::vector<CaseResult> cases;

    cases.push_back(run_case(
      "empty_active_batch",
      "none",
      current,
      [&](CaseResult& result, Stats&, auto& limit) {
        ManyPointFixture fixture;
        auto const baseline = fixture.memory();
        auto cursor = fixture.cursor();
        auto const before = cugeo::geometry::cuda::info(cursor);
        auto batch = cugeo::geometry::cuda::next(cursor, 1);
        auto const batch_info = cugeo::geometry::cuda::info(batch);
        auto const after = cugeo::geometry::cuda::info(cursor);
        require(batch_info.length == 0 && after.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE,
                "empty ACTIVE batch was treated as EOF");
        require(after.batches == before.batches + 1 &&
                  after.emitted_rows == before.emitted_rows,
                "empty ACTIVE progress snapshot");
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check_spatial(cugeo_geometry_cuda_pair_cursor_cancel(cursor.get(), &diagnostic), diagnostic);
        cugeo_geometry_cuda_result* none = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const status = cugeo_geometry_cuda_pair_cursor_next(
          cursor.get(), 1, &none, nullptr, &diagnostic);
        require(status == CUGEO_GEOMETRY_CUDA_CANCELLED && none == nullptr,
                "empty ACTIVE cancellation publication");
        batch.reset();
        cursor.reset();
        result.batches = after.batches;
        result.rows = after.emitted_rows;
        result.terminal_state = "cancelled_after_observation";
        result.spatial_status = status_name(status);
        result.diagnostic = diagnostic.message;
        result.spatial_retired = same_memory(baseline, fixture.memory());
        result.passed = result.spatial_retired && limit.get_allocated_bytes() == 0 &&
                        result.diagnostic == "pair cursor cancelled";
      }));

    cases.push_back(run_case(
      "capacity_one_progress",
      "none",
      current,
      [&](CaseResult& result, Stats&, auto& limit) {
        Fixture fixture;
        auto const baseline = fixture.memory();
        CurrentContext selected{fixture.cuda_context};
        rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
        auto cursor = fixture.cursor();
        std::vector<BatchColumns> owned;
        std::vector<Pair> actual;
        while (cugeo::geometry::cuda::info(cursor).state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
          auto batch = cugeo::geometry::cuda::next(cursor, 1);
          auto converted = consume(
            batch.get(), ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{limit});
          require(converted.host.size() <= 1, "capacity-one batch exceeded");
          actual.insert(actual.end(), converted.host.begin(), converted.host.end());
          owned.push_back(std::move(converted));
          ++result.batches;
          require(result.batches < 64, "capacity-one cursor did not terminate");
        }
        auto const receipt = cugeo::geometry::cuda::info(cursor);
        result.rows = actual.size();
        std::sort(actual.begin(), actual.end());
        require(actual == expected_pairs(fixture.data), "capacity-one pair bag");
        require(receipt.emitted_rows == result.rows && receipt.batches == result.batches,
                "capacity-one progress receipt");
        owned.clear();
        cursor.reset();
        stream.synchronize();
        result.terminal_state = "done";
        result.spatial_retired = same_memory(baseline, fixture.memory());
        result.passed = result.spatial_retired;
      }));

    cases.push_back(run_case(
      "retryable_capacity_failure",
      "none",
      current,
      [&](CaseResult& result, Stats&, auto& limit) {
        auto options = sample_options();
        options.output_rows = 1;
        Fixture fixture{options};
        auto const baseline = fixture.memory();
        CurrentContext selected{fixture.cuda_context};
        rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
        auto cursor = fixture.cursor();
        auto const before = cugeo::geometry::cuda::info(cursor);
        cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const status = cugeo_geometry_cuda_pair_cursor_next(
          cursor.get(), 2, &rejected, nullptr, &diagnostic);
        auto const after = cugeo::geometry::cuda::info(cursor);
        require(status == CUGEO_GEOMETRY_CUDA_CAPACITY && rejected == nullptr,
                "capacity rejection status/publication");
        require(after.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && after.batches == before.batches &&
                  after.emitted_rows == before.emitted_rows,
                "retryable capacity rejection advanced cursor");
        require(std::string{diagnostic.message} == "result capacity exceeds output row budget",
                "capacity rejection diagnostic");
        std::vector<Pair> actual;
        while (cugeo::geometry::cuda::info(cursor).state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
          auto batch = cugeo::geometry::cuda::next(cursor, 1);
          auto converted = consume(
            batch.get(), ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{limit});
          actual.insert(actual.end(), converted.host.begin(), converted.host.end());
          ++result.batches;
        }
        std::sort(actual.begin(), actual.end());
        require(actual == expected_pairs(fixture.data), "capacity retry pair bag");
        result.rows = actual.size();
        cursor.reset();
        stream.synchronize();
        result.terminal_state = "done_after_retry";
        result.spatial_status = status_name(status);
        result.diagnostic = diagnostic.message;
        result.spatial_retired = same_memory(baseline, fixture.memory());
        result.passed = result.spatial_retired;
      }));

    cases.push_back(run_case(
      "cancellation",
      "cancelled",
      current,
      [&](CaseResult& result, Stats&, auto& limit) {
        Fixture fixture;
        auto const baseline = fixture.memory();
        CurrentContext selected{fixture.cuda_context};
        rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
        auto cursor = fixture.cursor();
        auto batch = cugeo::geometry::cuda::next(cursor, 1);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto view = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
        Lease lease;
        check_spatial(cugeo_geometry_cuda_result_borrow_rows_device(
                        batch.get(),
                        reinterpret_cast<CUstream>(stream.value()),
                        &view,
                        &lease.value,
                        &diagnostic),
                      diagnostic);
        require(view.length == 1 && view.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS,
                "cancellation live pair lease");
        ::cudf::column_view borrowed{::cudf::data_type{::cudf::type_id::UINT64},
                                   1,
                                   view.left_rows,
                                   nullptr,
                                   0};
        auto owned = ::cudf::cast(borrowed,
                                ::cudf::data_type{::cudf::type_id::INT64},
                                ::cuda::stream_ref{stream},
                                rmm::device_async_resource_ref{limit});
        check_spatial(cugeo_geometry_cuda_pair_cursor_cancel(cursor.get(), &diagnostic), diagnostic);
        cugeo_geometry_cuda_result* output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto status = cugeo_geometry_cuda_pair_cursor_next(cursor.get(), 1, &output, nullptr, &diagnostic);
        require(status == CUGEO_GEOMETRY_CUDA_CANCELLED && output == nullptr,
                "cancelled cursor published output");
        require(std::string{diagnostic.message} == "pair cursor cancelled",
                "cancellation diagnostic");
        auto const cancelled = cugeo::geometry::cuda::info(cursor);
        require(cancelled.state == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
                  cancelled.terminal_status == CUGEO_GEOMETRY_CUDA_CANCELLED,
                "cancellation terminal receipt");
        output = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        status = cugeo_geometry_cuda_pair_cursor_next(cursor.get(), 1, &output, nullptr, &diagnostic);
        require(status == CUGEO_GEOMETRY_CUDA_CANCELLED && output == nullptr,
                "late cancelled call published output");
        require(std::string{diagnostic.message} ==
                  "cursor is terminal; complete pair bag is unavailable",
                "late cancellation diagnostic");
        auto const late_diagnostic = std::string{diagnostic.message};
        batch.reset();
        cursor.reset();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check_spatial(lease.release(diagnostic), diagnostic);
        std::int64_t host = -1;
        check(cudaMemcpyAsync(&host,
                              owned->view().data<std::int64_t>(),
                              sizeof(host),
                              cudaMemcpyDeviceToHost,
                              stream.value()));
        stream.synchronize();
        require(host >= 0 && host < 7,
                "cancelled sibling invalidated outstanding libcudf consumer");
        owned.reset();
        stream.synchronize();
        result.error = "cancelled";
        result.terminal_state = "cancelled";
        result.spatial_status = status_name(status);
        result.diagnostic = late_diagnostic;
        result.batches = 1;
        result.rows = 1;
        result.spatial_retired = same_memory(baseline, fixture.memory());
        result.passed = result.spatial_retired;
      }));

    cases.push_back(run_case(
      "terminal_consumer_failure",
      "consumer_allocation",
      current,
      [&](CaseResult& result, Stats& query, auto&) {
        Fixture fixture;
        auto const baseline = fixture.memory();
        CurrentContext selected{fixture.cuda_context};
        rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
        auto cursor = fixture.cursor();
        auto batch = cugeo::geometry::cuda::next(cursor, 1);
        result.batches = 1;
        rmm::mr::limiting_resource_adaptor reject{Any{query}, 0, 256};
        Gate gate;
        bool rejected = false;
        try {
          (void)consume(batch.get(), ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{reject});
        } catch (std::bad_alloc const&) {
          rejected = true;
          gate.fail("consumer_allocation");
        }
        stream.synchronize();
        require(rejected && reject.get_allocated_bytes() == 0,
                "consumer allocation rejection");
        batch.reset();
        cancel_and_drain(cursor, CUGEO_GEOMETRY_CUDA_CANCELLED, "pair cursor cancelled");
        auto const late_error = gate.error;
        require(gate.state == "failed" && late_error == "consumer_allocation" &&
                  !gate.published,
                "terminal failure changed on late observation");
        cursor.reset();
        result.error = gate.error;
        result.terminal_state = gate.state;
        result.spatial_status = "CUGEO_GEOMETRY_CUDA_CANCELLED";
        result.diagnostic = "pair cursor cancelled";
        result.spatial_retired = same_memory(baseline, fixture.memory());
        result.passed = result.spatial_retired && !gate.published;
      }));

    cases.push_back(run_case(
      "late_consumer_failure",
      "consumer_allocation",
      current,
      [&](CaseResult& result, Stats& query, auto& limit) {
        Fixture fixture;
        auto const baseline = fixture.memory();
        CurrentContext selected{fixture.cuda_context};
        rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
        auto cursor = fixture.cursor();
        Gate gate;
        auto first = cugeo::geometry::cuda::next(cursor, 1);
        auto first_columns = consume(
          first.get(), ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{limit});
        require(first_columns.host.size() == 1, "late failure first batch");
        gate.append(first_columns.host);
        first.reset();
        ++result.batches;
        auto second = cugeo::geometry::cuda::next(cursor, 1);
        ++result.batches;
        rmm::mr::limiting_resource_adaptor reject{Any{query}, 0, 256};
        bool rejected = false;
        try {
          (void)consume(second.get(), ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{reject});
        } catch (std::bad_alloc const&) {
          rejected = true;
          gate.fail("consumer_allocation");
        }
        stream.synchronize();
        require(rejected && reject.get_allocated_bytes() == 0,
                "late consumer allocation rejection");
        second.reset();
        cancel_and_drain(cursor, CUGEO_GEOMETRY_CUDA_CANCELLED, "pair cursor cancelled");
        require(gate.state == "failed" && gate.staged.empty() && !gate.published,
                "partial late-failure result was published");
        first_columns = {};
        cursor.reset();
        stream.synchronize();
        result.error = gate.error;
        result.terminal_state = gate.state;
        result.spatial_status = "CUGEO_GEOMETRY_CUDA_CANCELLED";
        result.diagnostic = "pair cursor cancelled";
        result.spatial_retired = same_memory(baseline, fixture.memory());
        result.passed = result.spatial_retired && !gate.published;
      }));

    cases.push_back(run_case(
      "atomic_result_publication",
      "none",
      current,
      [&](CaseResult& result, Stats&, auto& limit) {
        Fixture fixture;
        auto const baseline = fixture.memory();
        CurrentContext selected{fixture.cuda_context};
        rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
        auto cursor = fixture.cursor();
        Gate gate;
        while (cugeo::geometry::cuda::info(cursor).state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
          auto batch = cugeo::geometry::cuda::next(cursor, 1);
          auto converted = consume(
            batch.get(), ::cuda::stream_ref{stream}, rmm::device_async_resource_ref{limit});
          gate.append(converted.host);
          ++result.batches;
          require(!gate.published, "result published before cursor DONE");
        }
        result.rows = gate.staged.size();
        gate.publish();
        require(gate.published && *gate.published == expected_pairs(fixture.data),
                "atomic publication bag");
        cursor.reset();
        stream.synchronize();
        result.publication = true;
        result.published_rows = gate.published->size();
        result.terminal_state = gate.state;
        result.spatial_retired = same_memory(baseline, fixture.memory());
        result.passed = result.spatial_retired;
      }));

    cases.push_back(run_case(
      "lease_waits_for_libcudf_consumer",
      "none",
      current,
      [&](CaseResult& result, Stats&, auto& limit) {
        Fixture fixture;
        auto const baseline = fixture.memory();
        CurrentContext selected{fixture.cuda_context};
        rmm::cuda_stream consumer{rmm::cuda_stream::flags::non_blocking};
        rmm::cuda_stream control{rmm::cuda_stream::flags::non_blocking};
        auto cursor = fixture.cursor();
        auto batch = cugeo::geometry::cuda::next(cursor, 1);
        result.batches = 1;
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto view = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
        Lease lease;
        check_spatial(cugeo_geometry_cuda_result_borrow_rows_device(
                        batch.get(),
                        reinterpret_cast<CUstream>(consumer.value()),
                        &view,
                        &lease.value,
                        &diagnostic),
                      diagnostic);
        require(view.length == 1 && view.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS,
                "lease proof pair batch");
        ::cudf::column_view borrowed{::cudf::data_type{::cudf::type_id::UINT64},
                                   1,
                                   view.left_rows,
                                   nullptr,
                                   0};
        auto owned = ::cudf::cast(borrowed,
                                ::cudf::data_type{::cudf::type_id::INT64},
                                ::cuda::stream_ref{consumer},
                                rmm::device_async_resource_ref{limit});
        rmm::device_buffer wait_word{
          sizeof(std::uint32_t), ::cuda::stream_ref{control}, rmm::device_async_resource_ref{limit}};
        check(cudaMemsetAsync(wait_word.data(), 0, wait_word.size(), control.value()));
        control.synchronize();
        check_driver(cuStreamWaitValue32(reinterpret_cast<CUstream>(consumer.value()),
                                         reinterpret_cast<CUdeviceptr>(wait_word.data()),
                                         1,
                                         CU_STREAM_WAIT_VALUE_EQ));
        cudaEvent_t after_wait{};
        check(cudaEventCreateWithFlags(&after_wait, cudaEventDisableTiming));
        check(cudaEventRecord(after_wait, consumer.value()));
        batch.reset();
        cursor.reset();
        std::atomic<bool> release_armed{};
        std::atomic<bool> release_returned{};
        std::atomic<bool> observed_pending{};
        std::atomic<bool> observed_held{};
        std::atomic<cudaError_t> thread_runtime_status{cudaSuccess};
        std::atomic<CUresult> thread_write_status{CUDA_SUCCESS};
        std::jthread unblocker{[&] {
          thread_runtime_status.store(cudaSetDevice(fixture.ordinal),
                                      std::memory_order_release);
          while (!release_armed.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }
          std::this_thread::sleep_for(std::chrono::milliseconds{100});
          observed_pending.store(cudaEventQuery(after_wait) == cudaErrorNotReady,
                                 std::memory_order_release);
          observed_held.store(!release_returned.load(std::memory_order_acquire),
                              std::memory_order_release);
          thread_write_status.store(
            cuStreamWriteValue32(reinterpret_cast<CUstream>(control.value()),
                                 reinterpret_cast<CUdeviceptr>(wait_word.data()),
                                 1,
                                 CU_STREAM_WRITE_VALUE_DEFAULT),
            std::memory_order_release);
          auto const sync_status = cudaStreamSynchronize(control.value());
          if (thread_runtime_status.load(std::memory_order_acquire) == cudaSuccess) {
            thread_runtime_status.store(sync_status, std::memory_order_release);
          }
        }};
        auto const release_begin = std::chrono::steady_clock::now();
        release_armed.store(true, std::memory_order_release);
        auto const release_status = lease.release(diagnostic);
        release_returned.store(true, std::memory_order_release);
        auto const release_elapsed = std::chrono::steady_clock::now() - release_begin;
        unblocker.join();
        require(thread_runtime_status.load(std::memory_order_acquire) == cudaSuccess &&
                  thread_write_status.load(std::memory_order_acquire) == CUDA_SUCCESS,
                "consumer unblock thread failed");
        check(cudaEventSynchronize(after_wait));
        check(cudaEventDestroy(after_wait));
        require(release_status == CUGEO_GEOMETRY_CUDA_SUCCESS && diagnostic.message[0] == '\0',
                "lease release after consumer completion");
        require(observed_pending.load(std::memory_order_acquire) &&
                  observed_held.load(std::memory_order_acquire) &&
                  release_elapsed >= std::chrono::milliseconds{80},
                "lease release did not remain held behind consumer completion");
        std::int64_t host = -1;
        check(cudaMemcpyAsync(&host,
                              owned->view().data<std::int64_t>(),
                              sizeof(host),
                              cudaMemcpyDeviceToHost,
                              consumer.value()));
        consumer.synchronize();
        require(host >= 0 && host < 7, "libcudf-owned result after lease retirement");
        owned.reset();
        wait_word = {};
        consumer.synchronize();
        control.synchronize();
        result.rows = 1;
        result.lease_wait_proved = true;
        result.terminal_state = "lease_released_after_consumer";
        result.spatial_retired = same_memory(baseline, fixture.memory());
        result.passed = result.spatial_retired;
      }));

    bool passed = true;
    for (auto const& result : cases) {
      print_case(result);
      passed = passed && result.passed;
    }
    auto const current_bytes = current.get_bytes_counter();
    auto const current_allocations = current.get_allocations_counter();
    passed = passed && cases.size() == 8 && current_bytes.total == 0 &&
             current_bytes.value == 0 && current_allocations.total == 0 &&
             current_allocations.value == 0;
    std::cout << "{\"passed\":" << (passed ? "true" : "false")
              << ",\"qualification\":false,\"phase0_pair_gate_complete\":false"
                 ",\"contract_prototype_passed\":"
              << (passed ? "true" : "false")
              << ",\"cases\":" << cases.size()
              << ",\"explicit_nonblocking_stream\":true"
                 ",\"production_composite_implemented\":false"
                 ",\"prototype_atomic_publication\":true,\"current_total_bytes\":"
              << current_bytes.total << ",\"current_total_allocations\":"
              << current_allocations.total << ",\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"};
    bool comma = false;
    for (std::string line; std::getline(maps, line);) {
      if (comma) { std::cout << ','; }
      comma = true;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    require(passed, "pair lifetime/failure gate");
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
