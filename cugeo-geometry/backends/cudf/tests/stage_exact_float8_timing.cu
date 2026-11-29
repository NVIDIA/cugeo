// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A timing probe of grouped Float8 SUM strategies (not a ctest; run by hand):
//   cugeo_geometry_cudf_stage_exact_float8_timing [rows] [groups] [reps]
// (the keyless cliff: cugeo_geometry_cudf_stage_exact_float8_timing 4000000 1 5)

#include "stage_plan/stage_exact_float8.hpp"

#include <cub/device/device_segmented_reduce.cuh>
#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/join.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
using ColumnPtr = std::unique_ptr<::cudf::column>;

template <class T>
ColumnPtr upload(std::vector<T> const& host, ::cudf::type_id type, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr) {
  auto column = ::cudf::make_fixed_width_column(::cudf::data_type{type},
                                              static_cast<::cudf::size_type>(host.size()),
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  cudaMemcpyAsync(column->mutable_view().head<T>(), host.data(), host.size() * sizeof(T),
                  cudaMemcpyHostToDevice, stream.get());
  return column;
}

std::unique_ptr<::cudf::groupby_aggregation> sum() {
  return ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>();
}
std::unique_ptr<::cudf::groupby_aggregation> count() {
  return ::cudf::make_count_aggregation<::cudf::groupby_aggregation>(::cudf::null_policy::EXCLUDE);
}

void hash(::cudf::column_view keys, ::cudf::column_view values, ::cuda::stream_ref stream,
          rmm::device_async_resource_ref mr) {
  std::vector<::cudf::groupby::aggregation_request> requests(3);
  requests[0].values = values;
  requests[0].aggregations.push_back(sum());
  requests[1].values = values;
  requests[1].aggregations.push_back(count());
  requests[2].values = keys;  // stands in for the non-finite indicator sum
  requests[2].aggregations.push_back(sum());
  ::cudf::groupby::groupby grouping(::cudf::table_view{{keys}});
  auto result = grouping.aggregate(requests, stream, mr);
}

void exact(::cudf::column_view keys, ::cudf::column_view values, ::cuda::stream_ref stream,
           rmm::device_async_resource_ref mr) {
  std::vector<::cudf::groupby::aggregation_request> counts(1);
  counts[0].values = values;
  counts[0].aggregations.push_back(count());
  ::cudf::groupby::groupby grouping(::cudf::table_view{{keys}});
  auto [group_keys, group_counts] = grouping.aggregate(counts, stream, mr);
  auto digits = stage::exact_float8_digit_rows(values, stream, mr);
  std::vector<::cudf::column_view> rows{keys};
  for (auto const& column : digits->view()) rows.push_back(column);
  ::cudf::table_view side{rows};
  std::vector<::cudf::groupby::aggregation_request> sums(1);
  sums[0].values = side.column(2);
  sums[0].aggregations.push_back(sum());
  ::cudf::groupby::groupby by_bin(::cudf::table_view{{side.column(0), side.column(1)}});
  auto [bin_keys, bin_sums] = by_bin.aggregate(sums, stream, mr);
  auto [side_rows, group_rows] =
      ::cudf::inner_join(::cudf::table_view{{bin_keys->view().column(0)}}, group_keys->view(),
                       ::cudf::null_equality::EQUAL, stream, mr);
  auto const n = static_cast<::cudf::size_type>(side_rows->size());
  ::cudf::column_view const side_map{::cudf::data_type{::cudf::type_id::INT32}, n, side_rows->data(),
                                   nullptr, 0};
  ::cudf::column_view const group_map{::cudf::data_type{::cudf::type_id::INT32}, n,
                                    group_rows->data(), nullptr, 0};
  auto labels = ::cudf::scatter(::cudf::table_view{{group_map}}, side_map,
                              ::cudf::table_view{{group_map}}, stream, mr);
  auto const digit_view =
      ::cudf::table_view{{bin_keys->view().column(1), bin_sums[0].results[0]->view()}};
  auto const counts64 = ::cudf::cast(group_counts[0].results[0]->view(),
                                   ::cudf::data_type{::cudf::type_id::INT64}, stream, mr);
  auto result = stage::finalize_exact_float8(labels->view().column(0), digit_view,
                                             counts64->view(), true, stream, mr);
}

std::int64_t g_groups = 1;

// Finalization of raw digit rows labelled by key (keys are 0..groups-1).
void exact_raw(::cudf::column_view keys, ::cudf::column_view values, ::cuda::stream_ref stream,
               rmm::device_async_resource_ref mr) {
  auto const labels = ::cudf::cast(keys, ::cudf::data_type{::cudf::type_id::INT32}, stream, mr);
  auto digits = stage::exact_float8_digit_rows(values, stream, mr);
  auto const zeros = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT64},
                                                   static_cast<::cudf::size_type>(g_groups),
                                                   ::cudf::mask_state::UNALLOCATED, stream, mr);
  cudaMemsetAsync(zeros->mutable_view().data<std::int64_t>(), 0,
                  static_cast<std::size_t>(g_groups) * sizeof(std::int64_t), stream.get());
  auto result = stage::finalize_exact_float8(labels->view(), digits->view(), zeros->view(), false,
                                             stream, mr);
}

// The per-chunk cost alone (no finalization).
void exact_chunk(::cudf::column_view keys, ::cudf::column_view values, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr) {
  std::vector<::cudf::groupby::aggregation_request> counts(1);
  counts[0].values = values;
  counts[0].aggregations.push_back(count());
  ::cudf::groupby::groupby grouping(::cudf::table_view{{keys}});
  auto [group_keys, group_counts] = grouping.aggregate(counts, stream, mr);
  auto digits = stage::exact_float8_digit_rows(values, stream, mr);
  std::vector<::cudf::groupby::aggregation_request> sums(1);
  sums[0].values = digits->view().column(1);
  sums[0].aggregations.push_back(sum());
  ::cudf::groupby::groupby by_bin(::cudf::table_view{{keys, digits->view().column(0)}});
  auto result = by_bin.aggregate(sums, stream, mr);
}

void sorted(::cudf::column_view keys, ::cudf::column_view values, ::cuda::stream_ref stream,
            rmm::device_async_resource_ref mr) {
  auto order = ::cudf::sort(::cudf::table_view{{keys, values}}, {}, {}, stream, mr);
  ::cudf::groupby::groupby grouping(::cudf::table_view{{order->view().column(0)}},
                                  ::cudf::null_policy::EXCLUDE, ::cudf::sorted::YES);
  auto groups = grouping.get_groups(::cudf::table_view{{order->view().column(1)}}, stream, mr);
  auto const segments = static_cast<int>(groups.offsets.size()) - 1;
  auto sums = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::FLOAT64}, segments,
                                            ::cudf::mask_state::UNALLOCATED, stream, mr);
  rmm::device_uvector<::cudf::size_type> offsets(groups.offsets.size(), stream, mr);
  cudaMemcpyAsync(offsets.data(), groups.offsets.data(),
                  groups.offsets.size() * sizeof(::cudf::size_type), cudaMemcpyHostToDevice,
                  stream.get());
  std::size_t bytes{};
  auto const* in = groups.values->view().column(0).data<double>();
  auto* out = sums->mutable_view().data<double>();
  cub::DeviceSegmentedReduce::Sum(nullptr, bytes, in, out, segments, offsets.data(),
                                  offsets.data() + 1, stream.get());
  rmm::device_buffer scratch{bytes, stream, mr};
  cub::DeviceSegmentedReduce::Sum(scratch.data(), bytes, in, out, segments, offsets.data(),
                                  offsets.data() + 1, stream.get());
}

}

int main(int argc, char** argv) {
  auto const rows = argc > 1 ? std::atoll(argv[1]) : 30'000'000LL;
  auto const groups = argc > 2 ? std::atoll(argv[2]) : rows / 5;
  auto const reps = argc > 3 ? std::atoi(argv[3]) : 5;
  g_groups = groups;
  rmm::mr::cuda_async_memory_resource resource;
  rmm::device_async_resource_ref mr{resource};
  cudaStream_t raw{};
  cudaStreamCreate(&raw);
  ::cuda::stream_ref stream{raw};
  std::mt19937_64 rng{1};
  std::uniform_int_distribution<std::int64_t> key(0, groups - 1);
  std::uniform_real_distribution<double> distance(0.0, 0.1);
  std::vector<std::int64_t> host_keys(static_cast<std::size_t>(rows));
  std::vector<double> host_values(static_cast<std::size_t>(rows));
  for (auto& k : host_keys) k = key(rng);
  for (auto& v : host_values) v = distance(rng);
  auto keys = upload(host_keys, ::cudf::type_id::INT64, stream, mr);
  auto values = upload(host_values, ::cudf::type_id::FLOAT64, stream, mr);
  cudaStreamSynchronize(stream.get());
  struct Strategy {
    char const* name;
    void (*run)(::cudf::column_view, ::cudf::column_view, ::cuda::stream_ref,
                rmm::device_async_resource_ref);
  };
  for (auto const& s : {Strategy{"hash", hash}, Strategy{"exact", exact},
                        Strategy{"exact-chunk", exact_chunk}, Strategy{"exact-raw", exact_raw},
                        Strategy{"sorted", sorted}}) {
    std::vector<double> ms;
    for (int r = 0; r <= reps; ++r) {
      auto const t0 = std::chrono::steady_clock::now();
      s.run(keys->view(), values->view(), stream, mr);
      cudaStreamSynchronize(stream.get());
      auto const t1 = std::chrono::steady_clock::now();
      if (r > 0) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%s\trows %lld\tgroups %lld\tmedian %.1f ms\tmin %.1f\tmax %.1f\n", s.name,
                rows, groups, ms[ms.size() / 2], ms.front(), ms.back());
  }
  return 0;
}
