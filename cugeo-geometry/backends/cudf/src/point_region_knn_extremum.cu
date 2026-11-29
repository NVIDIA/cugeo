// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Nonnegative binary64 values, with zero canonicalized to +0, have the same
// unsigned bit order as numeric order.
#include "cuda_status.hpp"
#include "point_region_knn_average_top_k_internal.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>

using cugeo::geometry::cudf::detail::cuda_status;

namespace {

using cugeo::geometry::cudf::detail::point_region_knn_average::
    kPostgreSqlFloat8InvalidState;
using cugeo::geometry::cudf::detail::point_region_knn_average::
    kPostgreSqlFloat8MissingValue;

constexpr std::uint32_t kThreads = 256;

std::uint32_t blocks(std::uint64_t rows)
{
  return static_cast<std::uint32_t>((rows + kThreads - 1) / kThreads);
}

__global__ void fold_extrema(std::int32_t const* labels, double const* values,
                             std::uint64_t rows, std::uint64_t groups,
                             bool maximum, double* counts,
                             unsigned long long* extrema,
                             std::uint32_t* status)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  auto const group = labels[row];
  auto const value = values[row];
  if (group < 0 || static_cast<std::uint64_t>(group) >= groups ||
      !(value >= 0.0) || signbit(value)) {
    atomicCAS(status, 0u, kPostgreSqlFloat8InvalidState);
    return;
  }
  auto const bits =
      static_cast<unsigned long long>(__double_as_longlong(value));
  if (maximum) {
    atomicMax(extrema + group, bits);
  } else {
    atomicMin(extrema + group, bits);
  }
  atomicAdd(counts + group, 1.0);
}

__global__ void select_extrema(unsigned long long const* extrema,
                               double const* counts, std::uint64_t groups,
                               std::int32_t const* selected,
                               std::uint64_t count, double* values,
                               std::uint32_t* status)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= count) return;
  auto const group = selected[index];
  if (group < 0 || static_cast<std::uint64_t>(group) >= groups) {
    atomicCAS(status, 0u, kPostgreSqlFloat8InvalidState);
    return;
  }
  if (counts[group] == 0.0) {
    atomicCAS(status, 0u, kPostgreSqlFloat8MissingValue);
    return;
  }
  values[index] = __longlong_as_double(static_cast<long long>(extrema[group]));
}

cugeo_geometry_cudf_status launched()
{
  return cuda_status(cudaGetLastError());
}

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_reset_knn_extrema(
    std::uint64_t* extrema, std::uint64_t groups, bool maximum,
    void* stream) noexcept
{
  if (stream == nullptr || (groups != 0 && extrema == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (groups == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  return cuda_status(cudaMemsetAsync(extrema, maximum ? 0x00 : 0xFF, groups * sizeof(std::uint64_t),
                                     static_cast<cudaStream_t>(stream)));
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_fold_knn_extrema(
    std::int32_t const* labels, double const* values, std::uint64_t rows,
    std::uint64_t groups, bool maximum, double* counts,
    std::uint64_t* extrema, std::uint32_t* status, void* stream) noexcept
{
  if (stream == nullptr || status == nullptr ||
      (rows != 0 && (labels == nullptr || values == nullptr ||
                     counts == nullptr || extrema == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  (void)cudaGetLastError();
  if (rows != 0) {
    fold_extrema<<<blocks(rows), kThreads, 0,
                   static_cast<cudaStream_t>(stream)>>>(
        labels, values, rows, groups, maximum, counts,
        reinterpret_cast<unsigned long long*>(extrema), status);
  }
  return launched();
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_select_knn_extrema(
    std::uint64_t const* extrema, double const* counts, std::uint64_t groups,
    std::int32_t const* selected, std::uint64_t count, double* values,
    std::uint32_t* status, void* stream) noexcept
{
  if (stream == nullptr || status == nullptr ||
      (count != 0 && (extrema == nullptr || counts == nullptr ||
                      selected == nullptr || values == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  (void)cudaGetLastError();
  if (count != 0) {
    select_extrema<<<blocks(count), kThreads, 0,
                     static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<unsigned long long const*>(extrema), counts, groups,
        selected, count, values, status);
  }
  return launched();
}
