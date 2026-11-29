// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_status.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"
#include "stage_plan/stage_kernels.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/std/functional>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <limits>

#include <cfloat>
#include <cmath>
#include <cstdint>

using cugeo::geometry::cudf::detail::cuda_status;

namespace {

constexpr std::uint32_t kThreads = 256;

std::uint32_t blocks(std::uint64_t rows)
{
  return static_cast<std::uint32_t>((rows + kThreads - 1) / kThreads);
}

// Doubles mapped to unsigned keys whose integer order is the value order
// (every non-NaN value, both infinities included).
__device__ std::uint64_t order_key(double value)
{
  auto const bits = static_cast<std::uint64_t>(__double_as_longlong(value));
  return (bits >> 63) != 0 ? ~bits : bits | (std::uint64_t{1} << 63);
}

__device__ double from_order_key(std::uint64_t key)
{
  auto const bits = (key >> 63) != 0 ? key & ~(std::uint64_t{1} << 63) : ~key;
  return __longlong_as_double(static_cast<long long>(bits));
}

__global__ void fold_group_scores(std::int32_t const* labels,
                                  double const* row_scores, std::uint64_t rows,
                                  bool maximum, std::uint64_t* group_keys,
                                  unsigned long long* first_rows,
                                  std::uint32_t* group_rows)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  auto const group = labels[row];
  auto* const key =
      reinterpret_cast<unsigned long long*>(group_keys + group);
  if (maximum) {
    atomicMax(key, order_key(row_scores[row]));
  } else {
    atomicMin(key, order_key(row_scores[row]));
  }
  atomicMin(first_rows + group, static_cast<unsigned long long>(row));
  atomicAdd(group_rows + group, 1u);
}

struct RoundUpSum final {
  __device__ double operator()(double a, double b) const
  {
    return __dadd_ru(a, b);
  }
};

// The group score lands on the group's first row; every other row ranks
// below every group score (-DBL_MAX, as an evaluated row), so seeds and
// survivors are one row per group. An AVG group of n rows, each with k
// pairs, has the mean of its rows' real AVGs as its real AVG, so the
// directed-up mean of its rows' scores bounds it as well as their largest
// score does; the group keeps the smaller (a NaN mean, from opposite
// infinities, keeps the largest; a single row's mean is its score). A
// multi-row AVG group then widens its score by (2m + 4) units of 2^-53
// relative, m = n*k pairs: the group's rounded AVG stays within that of its
// real AVG.
__global__ void spread_group_scores(std::int32_t const* labels,
                                    std::uint64_t rows,
                                    std::uint64_t const* group_keys,
                                    unsigned long long const* first_rows,
                                    std::uint32_t const* group_rows,
                                    double const* group_sums,
                                    std::uint64_t pairs_per_row,
                                    double* scores)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  auto const group = labels[row];
  if (first_rows[group] != row) {
    scores[row] = -DBL_MAX;
    return;
  }
  auto score = from_order_key(group_keys[group]);
  auto const members = group_rows[group];
  if (group_sums != nullptr && members > 1) {
    score = fmin(score, __ddiv_ru(group_sums[group],
                                  static_cast<double>(members)));
  }
  if (pairs_per_row != 0 && members > 1 && isfinite(score)) {
    auto const pairs = static_cast<double>(members) *
                       static_cast<double>(pairs_per_row);
    auto const relative = __dmul_ru(__dadd_ru(__dmul_ru(2.0, pairs), 4.0),
                                    0x1p-53);
    score = __dadd_ru(score, __dmul_ru(fabs(score), relative));
  }
  // Strictly above every non-first row, however low the certificate.
  scores[row] = fmax(score, nextafter(-DBL_MAX, 0.0));
}

__global__ void mark_selected_groups(std::uint64_t const* selected,
                                     std::uint64_t count,
                                     std::int32_t const* labels,
                                     std::uint64_t rows,
                                     std::uint32_t* group_flags,
                                     std::uint32_t* status)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= count) return;
  auto const row = selected[index];
  if (row >= rows) {
    atomicCAS(status, 0u, 1u);
    return;
  }
  atomicCAS(group_flags + labels[row], 0u, 1u);
}

__global__ void flag_selected_group_rows(std::int32_t const* labels,
                                         std::uint64_t rows,
                                         std::uint32_t const* group_flags,
                                         std::uint8_t* row_flags,
                                         unsigned long long* flagged)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  auto const chosen = group_flags[labels[row]] == 1u;
  row_flags[row] = chosen ? 1 : 0;
  if (chosen) atomicAdd(flagged, 1ull);
}

// Retired groups (2) stay excluded from later calls; the others go back to
// untouched (0).
__global__ void retire_selected_groups(std::uint32_t* group_flags,
                                       std::uint64_t groups, bool retire)
{
  auto const group = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (group < groups && group_flags[group] == 1u) {
    group_flags[group] = retire ? 2u : 0u;
  }
}

template <class Key>
struct HeadFlag final {
  Key const* sorted;
  __device__ std::int32_t operator()(std::uint64_t index) const
  {
    return index == 0 || sorted[index] != sorted[index - 1] ? 1 : 0;
  }
};

// labels[row] = group, first_rows[group] = its smallest row: the sorted
// order is stable over ascending rows, so a run's head is its first row.
template <class Key>
__global__ void scatter_sorted_labels(Key const* sorted,
                                      std::int32_t const* sorted_rows,
                                      std::int32_t const* inclusive_heads,
                                      std::uint64_t rows, std::int32_t* labels,
                                      std::int32_t* first_rows)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= rows) return;
  auto const group = inclusive_heads[index] - 1;
  auto const row = sorted_rows[index];
  labels[row] = group;
  if (index == 0 || sorted[index] != sorted[index - 1]) {
    first_rows[group] = row;
  }
}

struct LabelLayout final {
  std::size_t sort_bytes{};
  std::size_t scan_bytes{};
  [[nodiscard]] std::size_t bytes() const
  {
    return sort_bytes > scan_bytes ? sort_bytes : scan_bytes;
  }
};

template <class Key>
cudaError_t label_sorted(void* scratch, std::size_t& bytes, void const* keys,
                         void* sorted, std::int32_t* row_buffer,
                         std::int32_t* sorted_rows, std::int32_t* heads,
                         std::uint64_t rows, std::int32_t* labels,
                         std::int32_t* first_rows, cudaStream_t stream)
{
  auto const count = static_cast<std::int64_t>(rows);
  auto const* const sorted_keys = static_cast<Key const*>(sorted);
  auto const flags = thrust::make_transform_iterator(
      thrust::counting_iterator<std::uint64_t>{0}, HeadFlag<Key>{sorted_keys});
  LabelLayout layout;
  auto status = cub::DeviceRadixSort::SortPairs(
      nullptr, layout.sort_bytes, static_cast<Key const*>(keys),
      static_cast<Key*>(sorted), row_buffer, sorted_rows, count, 0,
      static_cast<int>(sizeof(Key) * 8), stream);
  if (status != cudaSuccess) return status;
  status = cub::DeviceScan::InclusiveSum(nullptr, layout.scan_bytes, flags,
                                         heads, count, stream);
  if (status != cudaSuccess) return status;
  if (scratch == nullptr) {
    bytes = layout.bytes();
    return cudaSuccess;
  }
  if (bytes < layout.bytes()) return cudaErrorInvalidValue;
  status = cub::DeviceRadixSort::SortPairs(
      scratch, layout.sort_bytes, static_cast<Key const*>(keys),
      static_cast<Key*>(sorted), row_buffer, sorted_rows, count, 0,
      static_cast<int>(sizeof(Key) * 8), stream);
  if (status != cudaSuccess) return status;
  status = cub::DeviceScan::InclusiveSum(scratch, layout.scan_bytes, flags,
                                         heads, count, stream);
  if (status != cudaSuccess) return status;
  scatter_sorted_labels<<<blocks(rows), kThreads, 0, stream>>>(
      sorted_keys, sorted_rows, heads, rows, labels, first_rows);
  return cudaGetLastError();
}

cudaError_t label_by_width(std::uint32_t width, void* scratch,
                           std::size_t& bytes, void const* keys, void* sorted,
                           std::int32_t* row_buffer, std::int32_t* sorted_rows,
                           std::int32_t* heads, std::uint64_t rows,
                           std::int32_t* labels, std::int32_t* first_rows,
                           cudaStream_t stream)
{
  switch (width) {
    case 1:
      return label_sorted<std::uint8_t>(scratch, bytes, keys, sorted,
                                        row_buffer, sorted_rows, heads, rows,
                                        labels, first_rows, stream);
    case 2:
      return label_sorted<std::uint16_t>(scratch, bytes, keys, sorted,
                                         row_buffer, sorted_rows, heads, rows,
                                         labels, first_rows, stream);
    case 4:
      return label_sorted<std::uint32_t>(scratch, bytes, keys, sorted,
                                         row_buffer, sorted_rows, heads, rows,
                                         labels, first_rows, stream);
    case 8:
      return label_sorted<std::uint64_t>(scratch, bytes, keys, sorted,
                                         row_buffer, sorted_rows, heads, rows,
                                         labels, first_rows, stream);
    default: return cudaErrorInvalidValue;
  }
}

__global__ void count_group_rows(std::int32_t const* labels,
                                 std::uint64_t rows, std::uint32_t* counts)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row < rows) atomicAdd(counts + labels[row], 1u);
}

struct WideRow final {
  std::int32_t const* labels;
  std::uint32_t const* counts;
  __device__ bool operator()(std::int32_t row) const
  {
    return counts[labels[row]] > 1;
  }
};

// wide_rows lists, ascending, the rows of every group holding several rows.
cudaError_t select_wide_rows(void* scratch, std::size_t& bytes,
                             std::int32_t const* labels,
                             std::uint32_t const* counts, std::uint64_t rows,
                             std::int32_t* wide_rows,
                             std::uint64_t* wide_count, cudaStream_t stream)
{
  return cub::DeviceSelect::If(scratch, bytes,
                               thrust::counting_iterator<std::int32_t>{0},
                               wide_rows, wide_count,
                               static_cast<std::int64_t>(rows),
                               WideRow{labels, counts}, stream);
}

__global__ void gather_labels(std::int32_t const* labels,
                              std::int32_t const* rows, std::uint64_t count,
                              std::int32_t* gathered)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index < count) gathered[index] = labels[rows[index]];
}

// member_rows lists the wide rows by ascending label, ascending row within a
// label (a stable sort over ascending rows); member_labels are their labels.
cudaError_t sort_members(void* scratch, std::size_t& bytes,
                         std::int32_t const* wide_labels,
                         std::int32_t const* wide_rows, std::uint64_t members,
                         std::uint64_t groups, std::int32_t* member_labels,
                         std::int32_t* member_rows, cudaStream_t stream)
{
  auto end_bit = 1;
  while (end_bit < 31 && (std::uint64_t{1} << end_bit) < groups) ++end_bit;
  return cub::DeviceRadixSort::SortPairs(
      scratch, bytes, wide_labels, member_labels, wide_rows, member_rows,
      static_cast<std::int64_t>(members), 0, end_bit, stream);
}

// member_sums[j] = the directed-up running sum of the scores of the members
// of member j's label up to j, so a label's last member holds its group's
// sum. Each rounded-up addition is at least its exact sum, so the result is
// at least the exact group sum.
cudaError_t scan_members(void* scratch, std::size_t& bytes,
                         std::int32_t const* member_labels,
                         std::int32_t const* member_rows,
                         double const* scores, std::uint64_t members,
                         double* member_sums, cudaStream_t stream)
{
  auto const values =
      thrust::make_permutation_iterator(scores, member_rows);
  return cub::DeviceScan::InclusiveScanByKey(
      scratch, bytes, member_labels, values, member_sums, RoundUpSum{},
      static_cast<std::int64_t>(members), ::cuda::std::equal_to<>{}, stream);
}

__global__ void store_group_sums(std::int32_t const* member_labels,
                                 double const* member_sums,
                                 std::uint64_t members, double* group_sums)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= members) return;
  auto const label = member_labels[index];
  if (index + 1 == members || member_labels[index + 1] != label) {
    group_sums[label] = member_sums[index];
  }
}

cugeo_geometry_cudf_status launched()
{
  return cuda_status(cudaGetLastError());
}

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_wide_group_rows_scratch(
    std::uint64_t rows, std::uint64_t* scratch_bytes, void* stream) noexcept
{
  if (stream == nullptr || scratch_bytes == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows > static_cast<std::uint64_t>(
                 std::numeric_limits<std::int32_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  std::size_t bytes{};
  auto const result =
      select_wide_rows(nullptr, bytes, nullptr, nullptr, rows, nullptr,
                       nullptr, static_cast<cudaStream_t>(stream));
  (void)cudaGetLastError();
  if (result != cudaSuccess) return cuda_status(result);
  *scratch_bytes = static_cast<std::uint64_t>(bytes);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_knn_wide_group_rows(
    std::int32_t const* labels, std::uint64_t rows, std::uint64_t groups,
    std::uint32_t* group_counts, std::int32_t* wide_rows,
    std::uint64_t* wide_count, void* scratch, std::uint64_t scratch_bytes,
    void* stream) noexcept
{
  std::uint64_t required{};
  auto const query =
      cugeo_geometry_cudf_query_knn_wide_group_rows_scratch(rows, &required, stream);
  if (query != CUGEO_GEOMETRY_CUDF_SUCCESS) return query;
  if (scratch_bytes < required || wide_count == nullptr ||
      (groups != 0 && group_counts == nullptr) ||
      (rows != 0 && (labels == nullptr || wide_rows == nullptr ||
                     scratch == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  (void)cudaGetLastError();
  auto cleared = groups != 0
                     ? cudaMemsetAsync(group_counts, 0, groups * sizeof(std::uint32_t), cuda_stream)
                     : cudaSuccess;
  if (cleared == cudaSuccess) {
    cleared = cudaMemsetAsync(wide_count, 0, sizeof(std::uint64_t), cuda_stream);
  }
  if (cleared != cudaSuccess) {
    return cuda_status(cleared);
  }
  if (rows == 0) return launched();
  count_group_rows<<<blocks(rows), kThreads, 0, cuda_stream>>>(labels, rows,
                                                               group_counts);
  if (auto const status = launched(); status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
  auto available = static_cast<std::size_t>(scratch_bytes);
  if (auto const failed = select_wide_rows(scratch, available, labels, group_counts, rows,
                                           wide_rows, wide_count, cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  return launched();
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_group_members_scratch(
    std::uint64_t members, std::uint64_t groups, std::uint64_t* scratch_bytes,
    void* stream) noexcept
{
  if (stream == nullptr || scratch_bytes == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (members > static_cast<std::uint64_t>(
                    std::numeric_limits<std::int32_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  std::size_t sort_bytes{};
  std::size_t scan_bytes{};
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  auto result = sort_members(nullptr, sort_bytes, nullptr, nullptr, members,
                             groups, nullptr, nullptr, cuda_stream);
  if (result == cudaSuccess) {
    result = scan_members(nullptr, scan_bytes, nullptr, nullptr, nullptr,
                          members, nullptr, cuda_stream);
  }
  (void)cudaGetLastError();
  if (result != cudaSuccess) return cuda_status(result);
  *scratch_bytes = static_cast<std::uint64_t>(
      sort_bytes > scan_bytes ? sort_bytes : scan_bytes);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_knn_group_members(
    std::int32_t const* labels, std::uint64_t members, std::uint64_t groups,
    std::int32_t const* wide_rows, std::int32_t* wide_labels,
    std::int32_t* member_labels, std::int32_t* member_rows, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept
{
  std::uint64_t required{};
  auto const query = cugeo_geometry_cudf_query_knn_group_members_scratch(members, groups,
                                                           &required, stream);
  if (query != CUGEO_GEOMETRY_CUDF_SUCCESS) return query;
  if (scratch_bytes < required ||
      (members != 0 &&
       (labels == nullptr || wide_rows == nullptr || wide_labels == nullptr ||
        member_labels == nullptr || member_rows == nullptr ||
        scratch == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (members == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  (void)cudaGetLastError();
  gather_labels<<<blocks(members), kThreads, 0, cuda_stream>>>(
      labels, wide_rows, members, wide_labels);
  if (auto const status = launched(); status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
  auto available = static_cast<std::size_t>(scratch_bytes);
  if (auto const failed = sort_members(scratch, available, wide_labels, wide_rows, members, groups,
                                       member_labels, member_rows, cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  return launched();
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_group_knn_scores(
    std::int32_t const* labels, std::uint64_t rows, std::uint64_t groups,
    bool maximum, std::uint64_t pairs_per_row, double const* row_scores,
    double* scores, std::uint64_t* group_keys, std::uint64_t* first_rows,
    std::uint32_t* group_rows, std::uint64_t members,
    std::int32_t const* member_labels, std::int32_t const* member_rows,
    double* member_sums, double* group_sums, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept
{
  auto const mean = group_sums != nullptr;
  if (stream == nullptr ||
      (rows != 0 &&
       (labels == nullptr || row_scores == nullptr || scores == nullptr)) ||
      (groups != 0 && (group_keys == nullptr || first_rows == nullptr ||
                       group_rows == nullptr)) ||
      (mean && (pairs_per_row == 0 || !maximum || members > rows ||
                (members != 0 &&
                 (member_labels == nullptr || member_rows == nullptr ||
                  member_sums == nullptr || scratch == nullptr))))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (mean && members != 0) {
    std::uint64_t required{};
    auto const query = cugeo_geometry_cudf_query_knn_group_members_scratch(
        members, groups, &required, stream);
    if (query != CUGEO_GEOMETRY_CUDF_SUCCESS) return query;
    if (scratch_bytes < required) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  (void)cudaGetLastError();
  if (groups != 0) {
    auto cleared = cudaMemsetAsync(group_keys, maximum ? 0x00 : 0xFF,
                                   groups * sizeof(std::uint64_t), cuda_stream);
    if (cleared == cudaSuccess) {
      cleared = cudaMemsetAsync(first_rows, 0xFF, groups * sizeof(std::uint64_t), cuda_stream);
    }
    if (cleared == cudaSuccess) {
      cleared = cudaMemsetAsync(group_rows, 0, groups * sizeof(std::uint32_t), cuda_stream);
    }
    if (cleared != cudaSuccess) {
      return cuda_status(cleared);
    }
  }
  if (rows == 0) return launched();
  auto* const first = reinterpret_cast<unsigned long long*>(first_rows);
  fold_group_scores<<<blocks(rows), kThreads, 0, cuda_stream>>>(
      labels, row_scores, rows, maximum, group_keys, first, group_rows);
  if (auto const status = launched(); status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
  if (mean && members != 0) {
    auto available = static_cast<std::size_t>(scratch_bytes);
    if (auto const failed = scan_members(scratch, available, member_labels, member_rows, row_scores,
                                         members, member_sums, cuda_stream);
        failed != cudaSuccess) {
      return cuda_status(failed);
    }
    store_group_sums<<<blocks(members), kThreads, 0, cuda_stream>>>(
        member_labels, member_sums, members, group_sums);
  }
  spread_group_scores<<<blocks(rows), kThreads, 0, cuda_stream>>>(
      labels, rows, group_keys, first, group_rows,
      mean ? group_sums : nullptr, pairs_per_row, scores);
  return launched();
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_flag_knn_group_rows(
    std::uint64_t const* selected, std::uint64_t count,
    std::int32_t const* labels, std::uint64_t rows, std::uint64_t groups,
    bool retire, std::uint32_t* group_flags, std::uint8_t* row_flags,
    std::uint64_t* flagged, std::uint32_t* status, void* stream) noexcept
{
  if (stream == nullptr || flagged == nullptr || status == nullptr ||
      (count != 0 && selected == nullptr) ||
      (rows != 0 && (labels == nullptr || row_flags == nullptr)) ||
      (groups != 0 && group_flags == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  (void)cudaGetLastError();
  if (auto const failed = cudaMemsetAsync(flagged, 0, sizeof(std::uint64_t), cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  if (count != 0) {
    mark_selected_groups<<<blocks(count), kThreads, 0, cuda_stream>>>(
        selected, count, labels, rows, group_flags, status);
  }
  if (rows != 0) {
    flag_selected_group_rows<<<blocks(rows), kThreads, 0, cuda_stream>>>(
        labels, rows, group_flags, row_flags,
        reinterpret_cast<unsigned long long*>(flagged));
  }
  if (groups != 0) {
    retire_selected_groups<<<blocks(groups), kThreads, 0, cuda_stream>>>(
        group_flags, groups, retire);
  }
  return launched();
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_sorted_labels_scratch(
    std::uint32_t width, std::uint64_t rows, std::uint64_t* scratch_bytes,
    void* stream) noexcept
{
  if (stream == nullptr || scratch_bytes == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows > static_cast<std::uint64_t>(
                 std::numeric_limits<std::int32_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  std::size_t required{};
  auto const result = label_by_width(
      width, nullptr, required, nullptr, nullptr, nullptr, nullptr, nullptr,
      rows, nullptr, nullptr, static_cast<cudaStream_t>(stream));
  (void)cudaGetLastError();
  if (result == cudaErrorInvalidValue) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (result != cudaSuccess) return cuda_status(result);
  *scratch_bytes = static_cast<std::uint64_t>(required);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_label_knn_sorted_keys(
    void const* keys, std::uint32_t width, std::uint64_t rows, void* sorted,
    std::int32_t* row_buffer, std::int32_t* sorted_rows, std::int32_t* heads,
    std::int32_t* labels, std::int32_t* first_rows, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept
{
  std::uint64_t required{};
  auto const query =
      cugeo_geometry_cudf_query_knn_sorted_labels_scratch(width, rows, &required, stream);
  if (query != CUGEO_GEOMETRY_CUDF_SUCCESS) return query;
  if (scratch_bytes < required ||
      (rows != 0 &&
       (keys == nullptr || sorted == nullptr || row_buffer == nullptr ||
        sorted_rows == nullptr || heads == nullptr || labels == nullptr ||
        first_rows == nullptr || scratch == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  (void)cudaGetLastError();
  if (auto const status =
          cugeo::geometry::cudf::detail::stage::launch_sequence(row_buffer, 0, rows, cuda_stream);
      status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    return status;
  }
  auto available = static_cast<std::size_t>(scratch_bytes);
  if (auto const failed = label_by_width(width, scratch, available, keys, sorted, row_buffer,
                                         sorted_rows, heads, rows, labels, first_rows, cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  return launched();
}
