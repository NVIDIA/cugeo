// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone diagnostic only: owns the process-wide RMM resource during this run.
// Never link this resource replacement into the embedded cugeo-geometry-cudf backend.
#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Stats = rmm::mr::statistics_resource_adaptor;
using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
void require(bool ok, char const* msg) { if (!ok) throw std::runtime_error(msg); }
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct ProcessResource {
  Any previous;
  explicit ProcessResource(Stats const& resource)
    : previous{rmm::mr::set_current_device_resource(Any{resource})} {}
  ~ProcessResource() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

template<class T>
auto upload(std::vector<T> const& data, ::cudf::type_id type,
            ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto col = ::cudf::make_numeric_column(::cudf::data_type{type}, static_cast<::cudf::size_type>(data.size()),
                                      ::cudf::mask_state::UNALLOCATED, stream, mr);
  check(cudaMemcpyAsync(col->mutable_view().template data<T>(), data.data(), sizeof(T)*data.size(),
                        cudaMemcpyHostToDevice, stream.get()));
  stream.sync();
  return col;
}

void counter(char const* name, Stats const& resource, int64_t bytes_before, int64_t allocations_before) {
  auto b = resource.get_bytes_counter();
  auto a = resource.get_allocations_counter();
  std::cout << '"' << name << "\":{\"live_bytes\":" << b.value << ",\"peak_bytes\":" << b.peak
            << ",\"allocated_bytes\":" << b.total-bytes_before
            << ",\"allocations\":" << a.total-allocations_before << '}';
}

template<class F>
void observe(char const* stage, Stats const& explicit_resource, Stats const& current_resource,
             ::cuda::stream_ref stream, F&& action) {
  auto eb = explicit_resource.get_bytes_counter().total;
  auto ea = explicit_resource.get_allocations_counter().total;
  auto cb = current_resource.get_bytes_counter().total;
  auto ca = current_resource.get_allocations_counter().total;
  action();
  stream.sync();
  std::cout << "{\"stage\":\"" << stage << "\",";
  counter("explicit", explicit_resource, eb, ea);
  std::cout << ',';
  counter("current", current_resource, cb, ca);
  std::cout << "}\n";
}

void execute(Stats& explicit_resource, Stats& current_resource, ::cuda::stream_ref stream) {
  rmm::device_async_resource_ref mr{explicit_resource};
  auto keys = upload<int64_t>({1,1,2}, ::cudf::type_id::INT64, stream, mr);
  auto values = upload<int64_t>({1,1,1}, ::cudf::type_id::INT64, stream, mr);
  auto ids = upload<int32_t>({2,0,1}, ::cudf::type_id::INT32, stream, mr);
  auto mask = upload<int8_t>({1,0,1}, ::cudf::type_id::BOOL8, stream, mr);
  observe("cast", explicit_resource, current_resource, stream, [&] {
    auto result = ::cudf::cast(keys->view(), ::cudf::data_type{::cudf::type_id::INT32}, stream, mr);
    require(result->size()==3, "cast rows");
  });
  observe("minmax", explicit_resource, current_resource, stream, [&] {
    auto result = ::cudf::minmax(keys->view(), stream, mr);
    require(dynamic_cast<::cudf::numeric_scalar<int64_t> const&>(*result.second).value(stream)==2, "max");
  });
  observe("gather", explicit_resource, current_resource, stream, [&] {
    auto result = ::cudf::gather(::cudf::table_view{{keys->view()}}, ids->view(),
                             ::cudf::out_of_bounds_policy::DONT_CHECK,
                             ::cudf::negative_index_policy::NOT_ALLOWED, stream, mr);
    require(result->num_rows()==3, "gather rows");
  });
  observe("filter", explicit_resource, current_resource, stream, [&] {
    auto result = ::cudf::apply_retention_mask(::cudf::table_view{{keys->view()}}, mask->view(), stream, mr);
    require(result->num_rows()==2, "filter rows");
  });
  std::vector<::cudf::size_type> key_indices{0};
  std::vector<::cudf::groupby::streaming_aggregation_request> requests;
  requests.push_back({1,::cudf::make_sum_aggregation<::cudf::groupby_aggregation>()});
  auto const before_group = current_resource.get_bytes_counter().total;
  {
    ::cudf::groupby::streaming_groupby group{key_indices, requests, 3, ::cudf::null_policy::INCLUDE};
    for (auto stage : {"aggregate_first","aggregate_second"}) {
      observe(stage, explicit_resource, current_resource, stream, [&] {
        group.aggregate(::cudf::table_view{{keys->view(),values->view()}}, stream);
      });
    }
    require(current_resource.get_bytes_counter().total > before_group,
            "pinned release no longer exhibits expected current-resource group allocation");
    observe("finalize", explicit_resource, current_resource, stream, [&] {
      auto result=group.finalize(stream,mr);
      require(result.first->num_rows()==2 && result.second.size()==1 &&
              result.second[0].results.size()==1, "group result shape");
      auto const& counts=result.second[0].results[0];
      require(counts->type().id()==::cudf::type_id::INT64 && counts->null_count()==0, "count type");
      int64_t host_keys[2]{}, host_counts[2]{};
      check(cudaMemcpyAsync(host_keys,result.first->view().column(0).data<int64_t>(),
                            sizeof(host_keys),cudaMemcpyDeviceToHost,stream.get()));
      check(cudaMemcpyAsync(host_counts,counts->view().data<int64_t>(),
                            sizeof(host_counts),cudaMemcpyDeviceToHost,stream.get()));
      stream.sync();
      std::map<int64_t,int64_t> actual;
      for(int i=0;i<2;++i) require(actual.emplace(host_keys[i],host_counts[i]).second,"duplicate key");
      require(actual==std::map<int64_t,int64_t>{{1,4},{2,2}}, "complete two-batch bag");
    });
  }
  stream.sync();
}
}

int main() {
  try {
    check(cudaSetDevice(0));
    Stats current{Any{rmm::mr::cuda_memory_resource{}}};
    Stats explicit_resource{Any{rmm::mr::cuda_memory_resource{}}};
    ProcessResource process_owner{current};
    rmm::cuda_stream stream;
    execute(explicit_resource,current,::cuda::stream_ref{stream});
    stream.synchronize();
    std::cout << "{\"stage\":\"retirement\",\"explicit_live_bytes\":"
              << explicit_resource.get_bytes_counter().value << ",\"current_live_bytes\":"
              << current.get_bytes_counter().value << ",\"explicit_live_allocations\":"
              << explicit_resource.get_allocations_counter().value << ",\"current_live_allocations\":"
              << current.get_allocations_counter().value << "}\n";
    require(explicit_resource.get_bytes_counter().value==0 &&
            current.get_bytes_counter().value==0 &&
            explicit_resource.get_allocations_counter().value==0 &&
            current.get_allocations_counter().value==0, "tracked allocations not retired");
    std::cout << "{\"passed\":true,\"qualification\":false,\"embedded_cap_proven\":false,"
                 "\"explicit_live_bytes\":0,\"current_live_bytes\":0,\"result\":["
                 "{\"key\":1,\"count\":4},{\"key\":2,\"count\":2}],\"process_maps\":[";
    std::ifstream maps{"/proc/self/maps"};
    bool first=true;
    for(std::string line;std::getline(maps,line);) {
      if(!first) std::cout << ',';
      first=false;
      std::cout << std::quoted(line);
    }
    std::cout << "]}\n";
    return 0;
  } catch(std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
