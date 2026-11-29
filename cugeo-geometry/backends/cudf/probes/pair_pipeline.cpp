// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <sample_data.h>

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <rmm/cuda_stream.hpp>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Groups = std::map<std::optional<int64_t>, int64_t>;
using Column = std::unique_ptr<::cudf::column>;
using Resource = rmm::device_async_resource_ref;

void require(bool value, char const* message) {
  if (!value) throw std::runtime_error(message);
}
void checked(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void driver(CUresult status) {
  if (status != CUDA_SUCCESS) throw std::runtime_error("CUDA driver failure " + std::to_string(status));
}

struct CurrentContext {
  CUcontext previous{};
  explicit CurrentContext(CUcontext context) {
    driver(cuCtxGetCurrent(&previous));
    driver(cuCtxSetCurrent(context));
  }
  ~CurrentContext() { if (cuCtxSetCurrent(previous) != CUDA_SUCCESS) std::terminate(); }
};

struct Lease {
  cugeo_geometry_cuda_device_lease* value{};
  void release() {
    if (!value) return;
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_device_lease_release(value, &d), d);
    value = nullptr;
  }
  ~Lease() {
    // The probe fails rather than silently discarding a failed retirement.
    try { release(); } catch (...) { std::terminate(); }
  }
};

::cudf::size_type row_count(uint64_t n) {
  if (n > uint64_t(std::numeric_limits<::cudf::size_type>::max()))
    throw std::invalid_argument("libcudf source/batch row limit");
  return static_cast<::cudf::size_type>(n);
}

template<class T>
Column upload(std::vector<T> const& values, ::cudf::type_id type, ::cudf::bitmask_type valid,
              ::cuda::stream_ref stream, Resource mr) {
  require(values.size() <= 32, "small probe mask domain");
  auto column = ::cudf::make_numeric_column(::cudf::data_type{type}, row_count(values.size()),
                                          ::cudf::mask_state::ALL_VALID, stream, mr);
  auto view = column->mutable_view();
  if (!values.empty()) {
    checked(cudaMemcpyAsync(view.template data<T>(), values.data(), values.size()*sizeof(T), cudaMemcpyHostToDevice, stream.get()));
    checked(cudaMemcpyAsync(view.null_mask(), &valid, sizeof(valid), cudaMemcpyHostToDevice, stream.get()));
  }
  auto nulls = 0;
  for (size_t i = 0; i < values.size(); ++i) nulls += !((valid >> i) & 1U);
  column->set_null_count(nulls);
  stream.sync();  // Host input owners are temporary; preparation is explicit.
  return column;
}

Column narrow(uint64_t const* ids, uint64_t n, uint64_t source_rows,
              ::cuda::stream_ref stream, Resource mr) {
  auto length = row_count(n);
  row_count(source_rows);
  ::cudf::column_view view{::cudf::data_type{::cudf::type_id::UINT64}, length, ids, nullptr, 0};
  if (n) {
    auto extrema = ::cudf::minmax(view, stream, mr);
    auto const& maximum = dynamic_cast<::cudf::numeric_scalar<uint64_t> const&>(*extrema.second);
    if (!maximum.is_valid(stream) || maximum.value(stream) >= source_rows)
      throw std::invalid_argument("spatial row ID outside source domain");
  }
  return ::cudf::cast(view, ::cudf::data_type{::cudf::type_id::INT32}, stream, mr);
}

Groups export_groups(::cudf::column_view keys, ::cudf::column_view counts,
                     ::cuda::stream_ref stream, Resource mr) {
  require(keys.type().id() == ::cudf::type_id::INT64 && counts.type().id() == ::cudf::type_id::INT64,
          "wrong canonical result type");
  require(keys.size() == counts.size() && counts.null_count() == 0, "wrong result extent/validity");
  if (!keys.size()) return {};
  require(keys.size() <= 32, "probe result mask bound");
  ::cudf::numeric_scalar<int64_t> zero{0, true, stream, mr};
  auto defined_keys = ::cudf::replace_nulls(keys, zero, stream, mr);
  std::vector<int64_t> host_keys(keys.size()), host_counts(counts.size());
  ::cudf::bitmask_type mask = ~::cudf::bitmask_type{0};
  checked(cudaMemcpyAsync(host_keys.data(), defined_keys->view().data<int64_t>(), host_keys.size()*8,
                          cudaMemcpyDeviceToHost, stream.get()));
  checked(cudaMemcpyAsync(host_counts.data(), counts.data<int64_t>(), host_counts.size()*8,
                          cudaMemcpyDeviceToHost, stream.get()));
  if (keys.nullable()) checked(cudaMemcpyAsync(&mask, keys.null_mask(), sizeof(mask), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();  // Explicit final host export; NULL payloads were replaced on device.
  Groups result;
  for (size_t i = 0; i < host_keys.size(); ++i) {
    auto key = ((mask >> i) & 1U) ? std::optional<int64_t>{host_keys[i]} : std::nullopt;
    require(host_counts[i] > 0 && result.emplace(key, host_counts[i]).second, "invalid or repeated output group");
  }
  return result;
}

Groups expected(sample_data const& fixture, uint32_t operation, uint32_t order) {
  Groups groups;
  for (size_t p = 0; p < 7; ++p) for (size_t z = 0; z < 2; ++z) {
    if (fixture.point_states[p] != 2 || fixture.states[z] != 2) continue;
    double x = fixture.points[4*p], y = fixture.points[4*p+1], low = double(z), high = low+2;
    bool covered = x >= low && x <= high && y >= low && y <= high;
    bool interior = x > low && x < high && y > low && y < high;
    bool hit = operation == CUGEO_GEOMETRY_CUDA_INTERSECTS ? covered :
      operation == CUGEO_GEOMETRY_CUDA_CONTAINS ? order == CUGEO_GEOMETRY_CUDA_REGION_POINT && interior :
      operation == CUGEO_GEOMETRY_CUDA_WITHIN ? order == CUGEO_GEOMETRY_CUDA_POINT_REGION && interior :
      operation == CUGEO_GEOMETRY_CUDA_COVERS ? order == CUGEO_GEOMETRY_CUDA_REGION_POINT && covered :
      order == CUGEO_GEOMETRY_CUDA_POINT_REGION && covered;
    if (hit) ++groups[fixture.key_validity[z] ? std::optional<int64_t>{fixture.keys[z]} : std::nullopt];
  }
  return groups;
}

void pipeline(bool empty, uint32_t operation, uint32_t order, uint64_t capacity) {
  using namespace cugeo::geometry::cuda;
  sample_data fixture;
  sample_initialize(&fixture);
  if (empty) std::fill(std::begin(fixture.point_states), std::end(fixture.point_states), uint8_t{0});
  auto options = sample_options();
  options.point_tile = 4;
  auto context = create_context(options);
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  CUcontext cuda_context{};
  int32_t ordinal = -1;
  check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &cuda_context, &ordinal, &diagnostic), diagnostic);
  require(ordinal == 0 && cuda_context, "missing spatial primary context");
  CurrentContext current{cuda_context};
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  auto stream = ::cuda::stream_ref{owned_stream};
  require(stream.get() != nullptr, "default stream is not admitted");
  auto mr = ::cudf::get_current_device_resource_ref();
  auto points = cugeo::geometry::cuda::upload(context, fixture.point_desc);
  auto regions = cugeo::geometry::cuda::upload(context, fixture.region_desc);
  // Original-row keys only; user attribute keys and their NULL semantics
  // belong exclusively to libcudf.
  auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
  keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS; keys.rows = 2;
  auto index = prepare(context, regions, keys);
  auto metadata = info(index);
  auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
  request.operation = operation; request.operand_order = order; request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
  request.left_count = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? 7 : 2;
  request.expected_region_identity = metadata.region_identity;
  request.expected_key_version_hi = metadata.key_version_hi; request.expected_key_version_lo = metadata.key_version_lo;
  auto cursor = create_cursor(context, points, index, request);
  auto attributes = ::upload<int64_t>({fixture.keys[0], fixture.keys[1]}, ::cudf::type_id::INT64, 1U, stream, mr);
  std::vector<::cudf::size_type> key_indices{0};
  std::vector<::cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back({1, ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>()});
  auto key_capacity = row_count(std::max<uint64_t>(capacity, 2));
  require(uint64_t(key_capacity)+capacity <= uint64_t(std::numeric_limits<::cudf::size_type>::max()), "encoded key capacity");
  // First-slice count proof: each source is size_type-bounded and each original pair occurs once.
  require(uint64_t(row_count(7))*uint64_t(row_count(2)) <= uint64_t(std::numeric_limits<int64_t>::max()), "count bound");
  ::cudf::groupby::streaming_groupby grouping{
    key_indices, requests, key_capacity, ::cudf::null_policy::INCLUDE, mr};
  uint64_t pairs = 0, batches = 0;
  for (;;) {
    auto batch = next(cursor, capacity);
    auto view = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
    Lease lease;
    check(cugeo_geometry_cuda_result_borrow_rows_device(batch.get(), reinterpret_cast<CUstream>(stream.get()), &view, &lease.value, &diagnostic), diagnostic);
    require(view.cuda_context == cuda_context && view.device_ordinal == ordinal && view.length <= capacity
            && view.capacity >= view.length && view.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS
            && (!view.length || (view.left_rows && view.right_rows)), "foreign or malformed row lease");
    if (view.length) {
      auto left = narrow(view.left_rows, view.length, order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? 7 : 2, stream, mr);
      auto right = narrow(view.right_rows, view.length, order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? 2 : 7, stream, mr);
      auto const& region_ids = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? right : left;
      auto gathered = ::cudf::gather(::cudf::table_view{{attributes->view()}}, region_ids->view(),
                                  ::cudf::out_of_bounds_policy::DONT_CHECK, ::cudf::negative_index_policy::NOT_ALLOWED, stream, mr);
      ::cudf::numeric_scalar<int64_t> one{1, true, stream, mr};
      auto ones = ::cudf::make_column_from_scalar(one, row_count(view.length), stream, mr);
      grouping.aggregate(::cudf::table_view{{gathered->view().column(0), ones->view()}}, stream);
      lease.release();  // Completes queued readers before their borrowed owners retire.
      pairs += view.length;
    } else lease.release();
    ++batches;
    auto state = info(cursor).state;
    if (state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
    require(state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE, "incomplete spatial query");
  }
  Groups actual;
  if (pairs) {
    auto result = grouping.finalize(stream, mr);
    require(result.second.size() == 1 && result.second[0].results.size() == 1, "wrong aggregate results");
    actual = export_groups(result.first->view().column(0), result.second[0].results[0]->view(), stream, mr);
  } else {
    // Canonical empty keyed aggregation is a device table with two empty Int64 columns.
    auto key = ::cudf::make_empty_column(::cudf::type_id::INT64);
    auto count = ::cudf::make_empty_column(::cudf::type_id::INT64);
    actual = export_groups(key->view(), count->view(), stream, mr);
  }
  require(actual == expected(fixture, operation, order), "independent grouped bag mismatch");
  int64_t count = 0;
  for (auto const& item : actual) count += item.second;
  require(uint64_t(count) == pairs, "pair multiplicity changed");
  stream.sync();
  std::cout << "{\"case\":{\"empty\":" << (empty ? "true" : "false") << ",\"operation\":" << operation
            << ",\"order\":" << order << ",\"capacity\":" << capacity << "},\"pairs\":" << pairs
            << ",\"batches\":" << batches << ",\"groups\":" << actual.size() << ",\"result\":[";
  bool first = true;
  for (auto const& [key, value] : actual) {
    if (!first) std::cout << ',';
    first = false;
    std::cout << "{\"key\":";
    if (key) std::cout << *key;
    else std::cout << "null";
    std::cout << ",\"count\":" << value << '}';
  }
  std::cout << "],\"passed\":true}\n";
}

void relational_controls() {
  using namespace cugeo::geometry::cuda;
  auto context = create_context(sample_options());
  auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
  CUcontext cuda_context{};
  int32_t ordinal{};
  check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &cuda_context, &ordinal, &d), d);
  CurrentContext current{cuda_context};
  rmm::cuda_stream owned_stream{rmm::cuda_stream::flags::non_blocking};
  auto stream = ::cuda::stream_ref{owned_stream};
  auto mr = ::cudf::get_current_device_resource_ref();
  auto values = ::upload<int64_t>({10, 20, 30}, ::cudf::type_id::INT64, 7U, stream, mr);
  auto mask = ::upload<int8_t>({1, 0, 1}, ::cudf::type_id::BOOL8, 3U, stream, mr);
  auto filtered = ::cudf::apply_retention_mask(::cudf::table_view{{values->view()}}, mask->view(), stream, mr);
  require(filtered->num_rows() == 1, "filter retained FALSE or NULL mask");
  int64_t actual{};
  checked(cudaMemcpyAsync(&actual, filtered->view().column(0).data<int64_t>(), sizeof(actual), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  require(actual == 10, "filtered result changed row identity");
  int rejected = 0;
  try { row_count(uint64_t(std::numeric_limits<::cudf::size_type>::max())+1); }
  catch (std::invalid_argument const&) { ++rejected; }
  auto invalid_ids = ::upload<uint64_t>({UINT64_MAX}, ::cudf::type_id::UINT64, 1U, stream, mr);
  try { narrow(invalid_ids->view().data<uint64_t>(), 1, 3, stream, mr); }
  catch (std::invalid_argument const&) { ++rejected; }
  require(rejected == 2, "row width or device range rejection missing");
  std::cout << "{\"controls\":{\"true_only_filter\":true,\"row_limit_rejections\":2},\"passed\":true}\n";
}
}  // namespace

int main() {
  try {
    relational_controls();
    int cases = 0;
    for (bool empty : {false, true}) for (uint32_t op = 1; op <= 5; ++op)
      for (uint32_t order : {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT}) for (uint64_t capacity : {1U, 2U, 16U}) {
        pipeline(empty, op, order, capacity);
        ++cases;
      }
    require(cases == 60, "incomplete probe domain");
    std::cout << "{\"passed\":true,\"qualification\":false,\"cases\":" << cases << ",\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"};
    bool first = true;
    for (std::string line; std::getline(maps, line);) {
      if (!first) std::cout << ',';
      first = false;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
