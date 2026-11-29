// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Process-owned diagnostic: process resource changes occur only during probe setup.
#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Any   = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
using Stats = rmm::mr::statistics_resource_adaptor;
using Bag   = std::map<int64_t, int64_t>;

void require(bool value, char const* message)
{
  if (!value) { throw std::runtime_error(message); }
}

void check(cudaError_t value)
{
  if (value != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(value)); }
}

struct ProcessResource {
  Any previous;

  explicit ProcessResource(Stats const& resource)
    : previous{rmm::mr::set_current_device_resource(Any{resource})}
  {
  }

  ~ProcessResource() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

struct CaseResult {
  std::string name;
  std::string expected_exception;
  std::string exception{"none"};
  std::string synchronization_exception{"none"};
  bool semantics_matched{true};
  bool observation_matched{};
  bool resources_retired{};
  int64_t allocated_bytes{};
  int64_t allocations{};
  int64_t live_bytes{};
  int64_t live_allocations{};
  int64_t unexpected_current_bytes{};
  int64_t unexpected_current_allocations{};
  size_t charged_bytes{};
  std::map<std::string, std::string> details;
};

std::string classify(std::exception_ptr const& error)
{
  if (!error) { return "none"; }
  try {
    std::rethrow_exception(error);
  } catch (::cudf::logic_error const&) {
    return "::cudf::logic_error";
  } catch (std::invalid_argument const&) {
    return "std::invalid_argument";
  } catch (std::bad_alloc const&) {
    return "std::bad_alloc";
  } catch (::cudf::cuda_error const&) {
    return "::cudf::cuda_error";
  } catch (std::exception const&) {
    return "std::exception";
  } catch (...) {
    return "unknown";
  }
}

template <typename Action>
CaseResult observe(std::string name,
                   std::string expected_exception,
                   Stats const& query,
                   Stats const& current,
                   ::cuda::stream_ref stream,
                   Action&& action)
{
  CaseResult result;
  result.name               = std::move(name);
  result.expected_exception = std::move(expected_exception);
  auto const query_bytes_before = query.get_bytes_counter().total;
  auto const query_allocations_before = query.get_allocations_counter().total;
  auto const current_bytes_before = current.get_bytes_counter().total;
  auto const current_allocations_before = current.get_allocations_counter().total;
  std::exception_ptr error;
  std::exception_ptr synchronization_error;
  try {
    action(result);
  } catch (...) {
    error = std::current_exception();
  }
  try {
    stream.sync();
  } catch (...) {
    synchronization_error = std::current_exception();
  }

  auto const query_bytes = query.get_bytes_counter();
  auto const query_allocations = query.get_allocations_counter();
  auto const current_bytes = current.get_bytes_counter();
  auto const current_allocations = current.get_allocations_counter();
  result.exception = classify(error);
  result.synchronization_exception = classify(synchronization_error);
  result.allocated_bytes = query_bytes.total - query_bytes_before;
  result.allocations = query_allocations.total - query_allocations_before;
  result.live_bytes = query_bytes.value;
  result.live_allocations = query_allocations.value;
  result.unexpected_current_bytes = current_bytes.total - current_bytes_before;
  result.unexpected_current_allocations =
    current_allocations.total - current_allocations_before;
  result.resources_retired = result.live_bytes == 0 && result.live_allocations == 0 &&
                             result.charged_bytes == 0;
  result.observation_matched = result.exception == result.expected_exception &&
                               result.synchronization_exception == "none" &&
                               result.semantics_matched && result.resources_retired &&
                               result.unexpected_current_bytes == 0 &&
                               result.unexpected_current_allocations == 0;
  return result;
}

template <typename T>
auto upload(std::vector<T> const& values,
            ::cudf::type_id type,
            ::cuda::stream_ref stream,
            rmm::device_async_resource_ref mr)
{
  auto result = ::cudf::make_numeric_column(::cudf::data_type{type},
                                          static_cast<::cudf::size_type>(values.size()),
                                          ::cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  if (!values.empty()) {
    check(cudaMemcpyAsync(result->mutable_view().template data<T>(),
                          values.data(),
                          sizeof(T) * values.size(),
                          cudaMemcpyHostToDevice,
                          stream.get()));
  }
  stream.sync();
  return result;
}

auto input(std::vector<int64_t> const& keys,
           std::vector<int64_t> const& values,
           ::cuda::stream_ref stream,
           rmm::device_async_resource_ref mr)
{
  require(keys.size() == values.size(), "input shape");
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(upload(keys, ::cudf::type_id::INT64, stream, mr));
  columns.push_back(upload(values, ::cudf::type_id::INT64, stream, mr));
  return std::make_unique<::cudf::table>(std::move(columns));
}

auto sum_requests()
{
  std::vector<::cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back({1, ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>()});
  return requests;
}

Bag finalize_sum(::cudf::groupby::streaming_groupby const& group,
                 ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr)
{
  auto result = group.finalize(stream, mr);
  require(result.first->num_columns() == 1 && result.second.size() == 1 &&
            result.second[0].results.size() == 1,
          "sum result shape");
  auto const keys = result.first->view().column(0);
  auto const sums = result.second[0].results[0]->view();
  require(keys.type().id() == ::cudf::type_id::INT64 && sums.type().id() == ::cudf::type_id::INT64 &&
            keys.null_count() == 0 && sums.null_count() == 0 && keys.size() == sums.size(),
          "sum result types");
  std::vector<int64_t> host_keys(keys.size());
  std::vector<int64_t> host_sums(sums.size());
  if (keys.size() != 0) {
    check(cudaMemcpyAsync(host_keys.data(),
                          keys.data<int64_t>(),
                          sizeof(int64_t) * keys.size(),
                          cudaMemcpyDeviceToHost,
                          stream.get()));
    check(cudaMemcpyAsync(host_sums.data(),
                          sums.data<int64_t>(),
                          sizeof(int64_t) * sums.size(),
                          cudaMemcpyDeviceToHost,
                          stream.get()));
  }
  stream.sync();
  Bag bag;
  for (::cudf::size_type row = 0; row < keys.size(); ++row) {
    require(bag.emplace(host_keys[row], host_sums[row]).second, "duplicate sum output key");
  }
  return bag;
}

void print_case(CaseResult const& result)
{
  std::cout << "{\"case\":" << std::quoted(result.name)
            << ",\"expected_exception\":" << std::quoted(result.expected_exception)
            << ",\"exception\":" << std::quoted(result.exception)
            << ",\"synchronization_exception\":"
            << std::quoted(result.synchronization_exception)
            << ",\"semantics_matched\":" << (result.semantics_matched ? "true" : "false")
            << ",\"observation_matched\":"
            << (result.observation_matched ? "true" : "false")
            << ",\"resources_retired\":" << (result.resources_retired ? "true" : "false")
            << ",\"allocated_bytes\":" << result.allocated_bytes
            << ",\"allocations\":" << result.allocations
            << ",\"live_bytes\":" << result.live_bytes
            << ",\"live_allocations\":" << result.live_allocations
            << ",\"charged_bytes\":" << result.charged_bytes
            << ",\"unexpected_current_bytes\":" << result.unexpected_current_bytes
            << ",\"unexpected_current_allocations\":"
            << result.unexpected_current_allocations << ",\"details\":{";
  bool comma = false;
  for (auto const& [key, value] : result.details) {
    if (comma) { std::cout << ','; }
    comma = true;
    std::cout << std::quoted(key) << ':' << value;
  }
  std::cout << "}}\n";
}
}  // namespace

int main()
{
  try {
    check(cudaSetDevice(0));
    Stats current{Any{rmm::mr::cuda_memory_resource{}}};
    ProcessResource process_owner{current};
    Stats query{Any{rmm::mr::cuda_memory_resource{}}};
    rmm::mr::cuda_memory_resource input_resource;
    auto query_mr = rmm::device_async_resource_ref{query};
    auto input_mr = rmm::device_async_resource_ref{input_resource};
    rmm::cuda_stream stream;

    auto empty = input({}, {}, ::cuda::stream_ref{stream}, input_mr);
    auto ordinary = input({7, 7}, {20, 22}, ::cuda::stream_ref{stream}, input_mr);
    auto two_rows = input({1, 1}, {10, 20}, ::cuda::stream_ref{stream}, input_mr);
    auto one_row = input({1}, {1}, ::cuda::stream_ref{stream}, input_mr);
    auto capacity_rows = input({1, 2}, {10, 20}, ::cuda::stream_ref{stream}, input_mr);
    auto new_key = input({3}, {30}, ::cuda::stream_ref{stream}, input_mr);
    auto safe_sum = input({5, 5}, {std::numeric_limits<int64_t>::max() - 10, 9},
                          ::cuda::stream_ref{stream}, input_mr);
    auto overflowing_sum = input({5, 5}, {std::numeric_limits<int64_t>::max(), 1},
                                 ::cuda::stream_ref{stream}, input_mr);

    std::vector<CaseResult> results;
    results.push_back(observe("empty_keyed_batches_are_noops",
                              "none",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  4,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(empty->view(), ::cuda::stream_ref{stream});
                                auto const before_data = group.distinct_keys();
                                group.aggregate(ordinary->view(), ::cuda::stream_ref{stream});
                                group.aggregate(empty->view(), ::cuda::stream_ref{stream});
                                auto const bag = finalize_sum(group, ::cuda::stream_ref{stream}, query_mr);
                                result.details["distinct_after_first_empty"] =
                                  std::to_string(before_data);
                                result.details["result_key"] = "7";
                                result.details["result_sum"] =
                                  bag.size() == 1 && bag.contains(7) ? std::to_string(bag.at(7))
                                                                    : "null";
                                result.semantics_matched =
                                  before_data == 0 && bag == Bag{{7, 42}};
                              }));

    results.push_back(observe("uninitialized_finalize",
                              "::cudf::logic_error",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult&) {
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  4,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                (void)group.finalize(::cuda::stream_ref{stream}, query_mr);
                              }));

    results.push_back(observe("all_empty_keyed_finalize",
                              "::cudf::logic_error",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  4,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(empty->view(), ::cuda::stream_ref{stream});
                                group.aggregate(empty->view(), ::cuda::stream_ref{stream});
                                auto const distinct = group.distinct_keys();
                                result.details["distinct_keys"] = std::to_string(distinct);
                                result.semantics_matched = distinct == 0;
                                (void)group.finalize(::cuda::stream_ref{stream}, query_mr);
                              }));

    results.push_back(observe("empty_global_count_requires_backend_synthesis",
                              "::cudf::logic_error",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                std::vector<::cudf::size_type> key_indices;
                                std::vector<::cudf::groupby::streaming_aggregation_request> requests;
                                requests.push_back(
                                  {1,
                                   ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(
                                     ::cudf::null_policy::INCLUDE)});
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  1,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(empty->view(), ::cuda::stream_ref{stream});
                                result.details["backend_requirement_met"] = "false";
                                result.details["backend_synthesis_required"] = "true";
                                result.details["required_count"] = "0";
                                result.details["required_output_rows"] = "1";
                                result.details["streaming_output_rows"] = "null";
                                result.semantics_matched = group.distinct_keys() == 0;
                                (void)group.finalize(::cuda::stream_ref{stream}, query_mr);
                              }));

    results.push_back(observe("zero_key_capacity",
                              "std::invalid_argument",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                result.details["capacity"] = "0";
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  0,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                (void)group;
                              }));

    results.push_back(observe("batch_rows_exceed_key_capacity",
                              "std::invalid_argument",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                result.details["batch_rows"] = "2";
                                result.details["capacity"] = "1";
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  1,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(two_rows->view(), ::cuda::stream_ref{stream});
                              }));

    results.push_back(observe("transient_key_encoding_overflow",
                              "std::invalid_argument",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                auto const capacity = std::numeric_limits<::cudf::size_type>::max();
                                result.details["batch_rows"] = "1";
                                result.details["capacity"] = std::to_string(capacity);
                                result.details["capacity_plus_rows"] =
                                  std::to_string(static_cast<int64_t>(capacity) + 1);
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  capacity,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(one_row->view(), ::cuda::stream_ref{stream});
                              }));

    results.push_back(observe("transient_key_encoding_exact_boundary",
                              "std::bad_alloc",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                auto const capacity =
                                  std::numeric_limits<::cudf::size_type>::max() - 1;
                                result.details["batch_rows"] = "1";
                                result.details["budget"] = "0";
                                result.details["capacity"] = std::to_string(capacity);
                                result.details["capacity_plus_rows"] = std::to_string(
                                  static_cast<int64_t>(std::numeric_limits<::cudf::size_type>::max()));
                                result.details["large_upstream_allocation_avoided"] = "true";
                                rmm::mr::limiting_resource_adaptor limit{Any{query}, 0, 256};
                                try {
                                  std::vector<::cudf::size_type> key_indices{0};
                                  auto requests = sum_requests();
                                  ::cudf::groupby::streaming_groupby group{
                                    key_indices,
                                    requests,
                                    capacity,
                                    ::cudf::null_policy::EXCLUDE,
                                    rmm::device_async_resource_ref{limit}};
                                  group.aggregate(one_row->view(), ::cuda::stream_ref{stream});
                                } catch (...) {
                                  result.charged_bytes = limit.get_allocated_bytes();
                                  throw;
                                }
                                result.charged_bytes = limit.get_allocated_bytes();
                              }));

    results.push_back(observe("cumulative_distinct_key_admission",
                              "::cudf::logic_error",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  2,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(capacity_rows->view(), ::cuda::stream_ref{stream});
                                std::exception_ptr admission_error;
                                try {
                                  group.aggregate(new_key->view(), ::cuda::stream_ref{stream});
                                } catch (...) {
                                  admission_error = std::current_exception();
                                }
                                auto const partial = finalize_sum(group, ::cuda::stream_ref{stream}, query_mr);
                                result.details["capacity"] = "2";
                                result.details["distinct_before_rejection"] =
                                  std::to_string(group.distinct_keys());
                                result.details["partial_result_recoverable"] =
                                  partial == Bag{{1, 10}, {2, 20}} ? "true" : "false";
                                result.semantics_matched =
                                  admission_error != nullptr &&
                                  classify(admission_error) == "::cudf::logic_error" &&
                                  partial == Bag{{1, 10}, {2, 20}};
                                if (admission_error) { std::rethrow_exception(admission_error); }
                              }));

    results.push_back(observe("int64_sum_within_range",
                              "none",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  2,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(safe_sum->view(), ::cuda::stream_ref{stream});
                                auto const bag = finalize_sum(group, ::cuda::stream_ref{stream}, query_mr);
                                auto const expected = std::numeric_limits<int64_t>::max() - 1;
                                auto const actual = bag.size() == 1 && bag.contains(5)
                                                      ? std::optional<int64_t>{bag.at(5)}
                                                      : std::nullopt;
                                result.details["actual_sum"] =
                                  actual ? std::to_string(*actual) : "null";
                                result.details["expected_sum"] = std::to_string(expected);
                                result.details["fixed_width_int64"] = "true";
                                result.semantics_matched = actual && *actual == expected;
                              }));

    results.push_back(observe("int64_sum_overflow_wraps",
                              "none",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                std::vector<::cudf::size_type> key_indices{0};
                                auto requests = sum_requests();
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  2,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(overflowing_sum->view(), ::cuda::stream_ref{stream});
                                auto const bag = finalize_sum(group, ::cuda::stream_ref{stream}, query_mr);
                                auto const actual = bag.size() == 1 && bag.contains(5)
                                                      ? std::optional<int64_t>{bag.at(5)}
                                                      : std::nullopt;
                                result.details["actual_sum"] =
                                  actual ? std::to_string(*actual) : "null";
                                result.details["backend_overflow_handling_required"] = "true";
                                result.details["backend_requirement_met"] = "false";
                                result.details["libcudf_overflow_detected"] = "false";
                                result.details["wrapped_sum"] =
                                  std::to_string(std::numeric_limits<int64_t>::min());
                                result.semantics_matched =
                                  actual && *actual == std::numeric_limits<int64_t>::min();
                              }));

    results.push_back(observe("streaming_sum_overflow_request",
                              "std::invalid_argument",
                              query,
                              current,
                              ::cuda::stream_ref{stream},
                              [&](CaseResult& result) {
                                result.details["backend_alternative_required"] = "true";
                                result.details["streaming_sum_overflow_supported"] = "false";
                                std::vector<::cudf::groupby::streaming_aggregation_request> requests;
                                requests.push_back(
                                  {1,
                                   ::cudf::make_sum_overflow_aggregation<
                                     ::cudf::groupby_aggregation>()});
                                std::vector<::cudf::size_type> key_indices{0};
                                ::cudf::groupby::streaming_groupby group{
                                  key_indices,
                                  requests,
                                  2,
                                  ::cudf::null_policy::EXCLUDE,
                                  query_mr};
                                group.aggregate(overflowing_sum->view(), ::cuda::stream_ref{stream});
                              }));

    bool probe_passed = true;
    for (auto const& result : results) {
      print_case(result);
      probe_passed = probe_passed && result.observation_matched;
    }
    auto const query_bytes = query.get_bytes_counter();
    auto const query_allocations = query.get_allocations_counter();
    auto const current_bytes = current.get_bytes_counter();
    auto const current_allocations = current.get_allocations_counter();
    probe_passed = probe_passed && query_bytes.value == 0 && query_allocations.value == 0 &&
                   current_bytes.value == 0 && current_allocations.value == 0 &&
                   current_bytes.total == 0 && current_allocations.total == 0;

    std::cout << "{\"probe_passed\":" << (probe_passed ? "true" : "false")
              << ",\"qualification\":false,\"phase0_semantics_complete\":false"
                 ",\"cases\":"
              << results.size()
              << ",\"backend_requirements_unmet\":[\"empty_global_count_synthesis\","
                 "\"int64_sum_overflow_policy\"],\"query_live_bytes\":"
              << query_bytes.value << ",\"query_live_allocations\":"
              << query_allocations.value << ",\"current_total_bytes\":"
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
    require(probe_passed, "aggregation semantic, admission, or resource observation");
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
