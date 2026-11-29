// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_knn_exact_average.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "point_region_knn_average_top_k_internal.hpp"
#include "stage_plan/stage_exact_float8.hpp"

#include <cub/device/device_for.cuh>
#include <cudf/column/column_factories.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <utility>

namespace cugeo::geometry::cudf::detail::point_region_knn_average {
namespace {

namespace exact = cugeo::geometry::cudf::detail::stage;

// Compaction regroups the side buffer only once it has doubled since the
// last one, and never below this many rows, so each row is regrouped a
// bounded number of times and a small query never regroups.
constexpr std::size_t kCompactionFloor = std::size_t{1} << 22;

struct CountValues final {
  std::int32_t const* labels;
  std::uint64_t groups;
  double* counts;
  std::uint32_t* status;
  __device__ void operator()(std::size_t row) const {
    auto const label = labels[row];
    if (label < 0 || static_cast<std::uint64_t>(label) >= groups) {
      atomicCAS(status, 0u, kPostgreSqlFloat8InvalidState);
      return;
    }
    // Integer-valued doubles below 2^53 add exactly in any order.
    atomicAdd(counts + label, 1.0);
  }
};

struct WholeCounts final {
  double const* counts;
  std::int64_t* out;
  __device__ void operator()(std::size_t group) const {
    out[group] = static_cast<std::int64_t>(counts[group]);
  }
};

struct SelectAverages final {
  double const* all;
  double const* counts;
  std::uint64_t groups;
  std::int32_t const* selected;
  double* averages;
  std::uint32_t* status;
  __device__ void operator()(std::size_t output) const {
    auto const group = selected[output];
    if (group < 0 || static_cast<std::uint64_t>(group) >= groups) {
      atomicCAS(status, 0u, kPostgreSqlFloat8InvalidState);
      return;
    }
    if (counts[group] == 0.0) {
      atomicCAS(status, 0u, kPostgreSqlFloat8MissingValue);
      return;
    }
    averages[output] = all[group];
  }
};

}

ExactAverageRuns::ExactAverageRuns(std::size_t groups, ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref resource)
    : groups_{groups},
      keys_{0, stream, resource},
      digits_{0, stream, resource} {}

void ExactAverageRuns::reserve(std::size_t rows, ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref scratch) {
  auto const capacity = keys_.size() / sizeof(std::uint64_t);
  if (rows_ + rows <= capacity) return;
  if (rows_ >= kCompactionFloor && rows_ >= 2 * compacted_) {
    auto runs = exact::compact_exact_float8(
        {static_cast<std::uint64_t const*>(keys_.data()),
         static_cast<__int128_t const*>(digits_.data()), rows_},
        groups_, stream, scratch);
    // The compacted buffers keep rows_ entries of capacity.
    keys_ = std::move(runs.keys);
    digits_ = std::move(runs.digits);
    rows_ = compacted_ = runs.rows;
    if (rows_ + rows <= keys_.size() / sizeof(std::uint64_t)) return;
  }
  auto const wanted = std::max(2 * (keys_.size() / sizeof(std::uint64_t)), rows_ + rows);
  keys_.resize(wanted * sizeof(std::uint64_t), stream);
  digits_.resize(wanted * sizeof(__int128_t), stream);
}

void ExactAverageRuns::append(std::int32_t const* labels, double const* values,
                              std::size_t rows, double* counts, std::uint32_t* status,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref scratch) {
  if (rows == 0) return;
  require_cuda(cub::DeviceFor::Bulk(rows, CountValues{labels, groups_, counts, status},
                                    stream.get()),
               "count point-region KNN exact AVG values");
  if (read_device_u32(status, stream, "read point-region KNN exact AVG labels") != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "point-region KNN exact AVG labels");
  }
  reserve(rows, stream, scratch);
  rows_ += exact::exact_float8_label_runs(
      labels, values, rows, static_cast<std::uint64_t*>(keys_.data()) + rows_,
      static_cast<__int128_t*>(digits_.data()) + rows_, stream, scratch);
}

std::unique_ptr<::cudf::column> ExactAverageRuns::averages(
    double const* counts, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref scratch) const {
  auto whole = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::INT64}, static_cast<::cudf::size_type>(groups_),
      ::cudf::mask_state::UNALLOCATED, stream, scratch);
  if (groups_ != 0) {
    require_cuda(cub::DeviceFor::Bulk(
                     groups_,
                     WholeCounts{counts, whole->mutable_view().data<std::int64_t>()},
                     stream.get()),
                 "point-region KNN exact AVG counts");
  }
  auto result = exact::finalize_exact_float8(
      {static_cast<std::uint64_t const*>(keys_.data()),
       static_cast<__int128_t const*>(digits_.data()), rows_},
      whole->view(), true, stream, scratch);
  if (result.overflow) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow");
  }
  return std::move(result.values);
}

void select_exact_averages(double const* all, double const* counts, std::uint64_t groups,
                           std::int32_t const* selected, std::uint64_t count,
                           double* averages, std::uint32_t* status,
                           ::cuda::stream_ref stream) {
  if (count == 0) return;
  require_cuda(cub::DeviceFor::Bulk(
                   count, SelectAverages{all, counts, groups, selected, averages, status},
                   stream.get()),
               "select point-region KNN exact AVG");
}

}
