// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone diagnostic; owns the process resource only for observing allocation routing.
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
using Stats = rmm::mr::statistics_resource_adaptor;
using Rows = std::vector<std::pair<int64_t, std::optional<int64_t>>>;
void require(bool value, char const* message) {
  if (!value) throw std::runtime_error(message);
}
void check(cudaError_t value) {
  if (value != cudaSuccess) throw std::runtime_error(cudaGetErrorString(value));
}
struct ProcessResource {
  Any previous;
  explicit ProcessResource(Stats const& resource)
    : previous{rmm::mr::set_current_device_resource(Any{resource})} {}
  ~ProcessResource() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

template<class T>
auto upload(std::vector<T> const& values, std::vector<bool> const& valid, ::cudf::type_id type,
            ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto column = ::cudf::make_numeric_column(::cudf::data_type{type}, values.size(),
    valid.empty() ? ::cudf::mask_state::UNALLOCATED : ::cudf::mask_state::ALL_VALID, stream, mr);
  if (!values.empty()) check(cudaMemcpyAsync(column->mutable_view().template data<T>(), values.data(),
                                            sizeof(T)*values.size(), cudaMemcpyHostToDevice, stream.get()));
  if (!valid.empty()) {
    require(valid.size() == values.size(), "fixture validity dimensions");
    std::vector<::cudf::bitmask_type> words((valid.size()+31)/32, ~::cudf::bitmask_type{0});
    int nulls = 0;
    for (size_t row = 0; row < valid.size(); ++row) {
      if (!valid[row]) { words[row/32] &= ~(::cudf::bitmask_type{1} << (row%32)); ++nulls; }
    }
    check(cudaMemcpyAsync(column->mutable_view().null_mask(), words.data(), sizeof(::cudf::bitmask_type)*words.size(),
                          cudaMemcpyHostToDevice, stream.get()));
    stream.sync();
    column->set_null_count(nulls);
  }
  stream.sync();
  return column;
}

std::optional<bool> mask_at(int pattern, int row) {
  if (pattern == 0) return false;
  if (pattern == 1) return true;
  if (pattern == 2 || row%3 == 2) return std::nullopt;
  return row%3 == 0;
}

Rows export_rows(::cudf::table_view table, ::cuda::stream_ref stream) {
  require(table.num_columns() == 2 && table.num_rows() <= 9, "filter output dimensions");
  auto const ids = table.column(0), values = table.column(1);
  require(ids.type().id() == ::cudf::type_id::INT64 && values.type().id() == ::cudf::type_id::INT64 &&
          ids.null_count() == 0, "filter output types");
  if (table.num_rows() == 0) return {};
  std::vector<int64_t> host_ids(table.num_rows()), host_values(table.num_rows());
  ::cudf::bitmask_type valid = ~::cudf::bitmask_type{0};
  check(cudaMemcpyAsync(host_ids.data(), ids.data<int64_t>(), sizeof(int64_t)*host_ids.size(),
                        cudaMemcpyDeviceToHost, stream.get()));
  if (values.nullable()) check(cudaMemcpyAsync(&valid, values.null_mask(), sizeof(valid),
                                               cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  for (int row = 0; row < table.num_rows(); ++row) {
    // NULL payloads are not observable values and need not be initialized by an operator.
    if (valid & (::cudf::bitmask_type{1} << row)) {
      check(cudaMemcpyAsync(&host_values[row], values.data<int64_t>()+row, sizeof(int64_t),
                            cudaMemcpyDeviceToHost, stream.get()));
    }
  }
  stream.sync();
  Rows result;
  for (int row = 0; row < table.num_rows(); ++row) {
    result.emplace_back(host_ids[row], (valid & (::cudf::bitmask_type{1} << row))
      ? std::optional<int64_t>{host_values[row]} : std::nullopt);
  }
  return result;
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    Stats current{Any{rmm::mr::cuda_memory_resource{}}};
    ProcessResource process_owner{current};
    rmm::mr::cuda_memory_resource input_resource;
    auto input_mr = rmm::device_async_resource_ref{input_resource};
    rmm::cuda_stream stream;
    int cases = 0;
    for (int count : {0, 9}) for (int input_offset : {0, 1}) for (int mask_offset : {0, 33}) {
      for (int pattern = 0; pattern < 4; ++pattern) for (int payload : {0, 1}) {
        std::vector<int64_t> ids(count+input_offset, -999), values(count+input_offset, -777);
        std::vector<bool> value_valid(count+input_offset, true);
        int value_nulls = 0;
        for (int row = 0; row < count; ++row) {
          ids[row+input_offset] = row; values[row+input_offset] = 100+row;
          value_valid[row+input_offset] = row%3 != 1;
          if (row%3 == 1) ++value_nulls;
        }
        std::vector<int8_t> mask(count+mask_offset, pattern == 1 ? 0 : 1);
        std::vector<bool> mask_valid(count+mask_offset, true);
        int mask_nulls = 0;
        for (int row = 0; row < count; ++row) {
          auto value = mask_at(pattern, row);
          mask[row+mask_offset] = value ? int8_t{*value} : int8_t{static_cast<int8_t>(payload)};
          mask_valid[row+mask_offset] = value.has_value();
          if (!value) ++mask_nulls;
        }
        auto id_owner = upload(ids, {}, ::cudf::type_id::INT64, ::cuda::stream_ref{stream}, input_mr);
        auto value_owner = upload(values, value_valid, ::cudf::type_id::INT64, ::cuda::stream_ref{stream}, input_mr);
        auto mask_owner = upload(mask, mask_valid, ::cudf::type_id::BOOL8, ::cuda::stream_ref{stream}, input_mr);
        ::cudf::column_view id_view{::cudf::data_type{::cudf::type_id::INT64}, count,
          id_owner->view().head(), nullptr, 0, input_offset};
        ::cudf::column_view value_view{::cudf::data_type{::cudf::type_id::INT64}, count,
          value_owner->view().head(), value_owner->view().null_mask(), value_nulls, input_offset};
        ::cudf::column_view mask_view{::cudf::data_type{::cudf::type_id::BOOL8}, count,
          mask_owner->view().head(), mask_owner->view().null_mask(), mask_nulls, mask_offset};
        ::cudf::table_view input{{id_view, value_view}};
        for (bool deletion : {false, true}) {
          Rows expected;
          for (int row = 0; row < count; ++row) {
            auto value = mask_at(pattern, row);
            if (value && *value != deletion) expected.emplace_back(row,
              row%3 == 1 ? std::nullopt : std::optional<int64_t>{100+row});
          }
          bool succeeded = false;
          for (size_t budget : {size_t{0}, size_t{256}, size_t{4096}, size_t{32768},
                                size_t{65536}, size_t{1048576}}) {
            Stats query{Any{rmm::mr::cuda_memory_resource{}}};
            rmm::mr::limiting_resource_adaptor limit{Any{query}, budget, 256};
            auto const before = current.get_allocations_counter().total;
            bool rejected = false; Rows actual;
            try {
              auto mr = rmm::device_async_resource_ref{limit};
              auto output = deletion ? ::cudf::apply_deletion_mask(input, mask_view, ::cuda::stream_ref{stream}, mr)
                                     : ::cudf::apply_retention_mask(input, mask_view, ::cuda::stream_ref{stream}, mr);
              actual = export_rows(output->view(), ::cuda::stream_ref{stream});
            } catch (std::bad_alloc const&) { rejected = true; }
            stream.synchronize();
            auto const unexpected = current.get_allocations_counter().total-before;
            bool const passed = (rejected || actual == expected) && !(succeeded && rejected) &&
              (count != 0 || !rejected) && (count == 0 || budget != 0 || rejected) &&
              unexpected == 0 && query.get_bytes_counter().value == 0 &&
              query.get_allocations_counter().value == 0 && limit.get_allocated_bytes() == 0;
            std::cout << "{\"rows\":" << count << ",\"input_offset\":" << input_offset
                      << ",\"mask_offset\":" << mask_offset << ",\"pattern\":" << pattern
                      << ",\"null_payload\":" << payload << ",\"deletion\":" << (deletion ? "true" : "false")
                      << ",\"budget\":" << budget << ",\"rejected\":" << (rejected ? "true" : "false")
                      << ",\"unexpected_current_allocations\":" << unexpected
                      << ",\"peak_requested_bytes\":" << query.get_bytes_counter().peak
                      << ",\"live_bytes\":" << query.get_bytes_counter().value
                      << ",\"live_allocations\":" << query.get_allocations_counter().value
                      << ",\"charged_bytes\":" << limit.get_allocated_bytes() << ",\"result\":[";
            bool comma = false;
            for (auto const& [id, value] : actual) {
              if (comma) std::cout << ',';
              comma = true; std::cout << "{\"id\":" << id << ",\"value\":";
              if (value) std::cout << *value; else std::cout << "null";
              std::cout << '}';
            }
            std::cout << "],\"passed\":" << (passed ? "true" : "false") << "}\n";
            require(passed, "filter routing, ordered rows, nulls, allocation outcome or cleanup");
            succeeded = succeeded || !rejected; ++cases;
          }
          require(succeeded, "no successful filter within tested budgets");
        }
      }
    }
    require(current.get_bytes_counter().value == 0 && current.get_allocations_counter().value == 0,
            "current resource retirement");
    std::cout << "{\"passed\":true,\"qualification\":false,\"cases\":" << cases << ",\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"}; bool comma = false;
    for (std::string line; std::getline(maps,line);) {
      if (comma) std::cout << ',';
      comma = true; std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
