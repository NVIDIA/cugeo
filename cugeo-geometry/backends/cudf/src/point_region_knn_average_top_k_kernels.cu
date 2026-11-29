// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_knn_average_top_k_kernels.hpp"

#include "cuda_status.hpp"
#include "postgres_float8_accum.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/device_topk.cuh>
#include <cub/device/device_transform.cuh>
#include <cuda/__execution/determinism.h>
#include <cuda/__execution/output_ordering.h>
#include <cuda/__execution/require.h>
#include <cuda/std/functional>
#include <cuda/stream_ref>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "Q12 asynchronous CCCL compaction forbids CUB debug synchronization"
#endif

static_assert(sizeof(std::size_t) == sizeof(std::uint64_t),
              "Q12 CCCL compaction requires a 64-bit host size type");

using cugeo::geometry::cudf::detail::cuda_status;

namespace {

enum : std::uint32_t {
  kAverageOk = 0,
  kAverageMalformedJoin = 1,
  kAverageFiniteOverflow = 2,
  kAverageInvalidState = 3,
  kAverageMissingValue = 4,
};

struct ordinal {
  __device__ std::int64_t operator()(std::uint64_t row) const
  {
    return static_cast<std::int64_t>(row);
  }
};

__global__ void validate_page_rows(std::uint64_t const* query_rows,
                                   std::uint64_t const* target_rows,
                                   std::uint64_t rows,
                                   std::uint64_t query_row_count,
                                   std::uint64_t target_row_count,
                                   std::uint32_t* status)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row < rows &&
      (query_rows[row] >= query_row_count ||
       target_rows[row] >= target_row_count)) {
    atomicCAS(status, kAverageOk, kAverageMalformedJoin);
  }
}

__global__ void retain_bound_page(
    std::uint64_t const* query_rows, double const* bounds,
    std::uint64_t rows, std::uint64_t expected_first,
    std::uint64_t const* selected, std::uint64_t query_row_count,
    bool lower_bounds, bool negate, double* scores, std::uint32_t* status)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  auto const query = query_rows[row];
  auto const bound = bounds[row];
  auto const expected =
      selected != nullptr ? selected[expected_first + row] : expected_first + row;
  // An unproved row carries the infinity on the direction's loose side.
  auto const malformed_bound =
      isnan(bound) || (isfinite(bound) && bound < 0.0) ||
      (isinf(bound) && (signbit(bound) != 0) != lower_bounds);
  if (query != expected || query >= query_row_count || malformed_bound) {
    atomicCAS(status, kAverageOk, kAverageMalformedJoin);
    return;
  }
  auto const score = negate ? -bound : bound;
  // Both certificates of a refined row hold, so the tighter one is kept.
  scores[query] = selected != nullptr ? fmin(scores[query], score) : score;
}

__global__ void demote_rows(std::uint64_t const* rows, std::uint64_t count,
                            std::uint64_t query_row_count, double* scores,
                            std::uint32_t* status)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= count) return;
  auto const row = rows[index];
  if (row >= query_row_count) {
    atomicCAS(status, kAverageOk, kAverageMalformedJoin);
    return;
  }
  scores[row] = -DBL_MAX;
}

__device__ bool contains_sorted(std::uint64_t const* values,
                                std::uint64_t count,
                                std::uint64_t sought)
{
  auto const original_count = count;
  std::uint64_t first{};
  while (first < count) {
    auto const middle = first + (count - first) / 2;
    auto const value = values[middle];
    if (value < sought) {
      first = middle + 1;
    } else {
      count = middle;
    }
  }
  return first < original_count && values[first] == sought;
}

// Rows are the retained ranking-score positions, already authenticated per
// page. A survivor is a nonseed row whose score is not finite or is at least
// the finite oriented threshold; equality is retained and counted. For LOWER
// certificates score = -lower and threshold = -AVG threshold, so this is
// lower <= threshold with -INFINITY (unproved) surviving.
__global__ void classify_upper_survivors(
    double const* upper_bounds, std::uint64_t rows,
    std::uint64_t const* sorted_seed_rows, std::uint64_t seed_count,
    double finite_threshold, std::uint8_t* flags,
    std::uint64_t* threshold_equal_count)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  auto const upper = upper_bounds[row];
  auto const seed = contains_sorted(sorted_seed_rows, seed_count, row);
  auto const finite = isfinite(upper);
  flags[row] = static_cast<std::uint8_t>(
      !seed && (!finite || upper >= finite_threshold));
  if (!seed && finite && upper == finite_threshold) {
    atomicAdd(reinterpret_cast<unsigned long long*>(threshold_equal_count),
              1ULL);
  }
}

struct FlagCount {
  __device__ std::uint64_t operator()(std::uint8_t flag) const
  {
    return flag != 0 ? 1 : 0;
  }
};

// The cutoff is the limit-th largest certificate, so every row at or above it
// is a seed candidate and no row below it can be one.
struct AtLeastCutoff {
  double const* upper_bounds{};
  double const* cutoff{};
  __device__ bool operator()(std::uint64_t row) const
  {
    return upper_bounds[row] >= *cutoff;
  }
};

struct CountAtLeastCutoff {
  double const* cutoff{};
  __device__ std::uint64_t operator()(double upper) const
  {
    return upper >= *cutoff ? 1 : 0;
  }
};

__global__ void gather_candidate_bounds(std::uint64_t const* rows,
                                        std::uint64_t count,
                                        double const* upper_bounds,
                                        double* candidate_bounds)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index < count) candidate_bounds[index] = upper_bounds[rows[index]];
}

__global__ void validate_selected_domain_ownership(
    std::uint64_t const* query_rows, std::uint64_t rows,
    std::uint32_t domain_ordinal, std::uint32_t* owners,
    std::uint32_t* status)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                   threadIdx.x;
  if (row >= rows) return;
  auto const previous = atomicCAS(owners + query_rows[row], 0,
                                  domain_ordinal);
  if (previous != 0 && previous != domain_ordinal) {
    atomicCAS(status, kAverageOk, kAverageMalformedJoin);
  }
}

__global__ void gather_seed_groups(
    std::uint64_t const* seed_rows, std::uint64_t seed_count,
    std::int32_t const* group_labels, std::uint64_t query_rows,
    std::uint64_t groups, std::int32_t* seed_groups,
    std::uint32_t* status)
{
  auto const seed = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
  if (seed >= seed_count) return;
  auto const query = seed_rows[seed];
  if (query >= query_rows) {
    atomicCAS(status, kAverageOk, kAverageInvalidState);
    return;
  }
  auto const group = group_labels[query];
  if (group < 0 || static_cast<std::uint64_t>(group) >= groups) {
    atomicCAS(status, kAverageOk, kAverageInvalidState);
    return;
  }
  seed_groups[seed] = group;
}

__global__ void ordered_average_transition(
    std::int32_t const* sorted_rows, std::int32_t const* group_labels,
    double const* values, std::uint64_t rows, std::uint64_t groups,
    double* counts, double* sums, double* sum_squares,
    std::uint32_t* status)
{
  auto const position = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (position >= rows) return;
  auto row = sorted_rows[position];
  if (row < 0 || static_cast<std::uint64_t>(row) >= rows) {
    atomicCAS(status, kAverageOk, kAverageInvalidState);
    return;
  }
  auto const group = group_labels[row];
  if (group < 0 || static_cast<std::uint64_t>(group) >= groups) {
    atomicCAS(status, kAverageOk, kAverageInvalidState);
    return;
  }
  if (position != 0) {
    auto const previous_row = sorted_rows[position - 1];
    if (previous_row < 0 ||
        static_cast<std::uint64_t>(previous_row) >= rows) {
      atomicCAS(status, kAverageOk, kAverageInvalidState);
      return;
    }
    if (group_labels[previous_row] == group) return;
  }

  auto count = counts[group];
  auto sum = sums[group];
  auto sum_of_squares = sum_squares[group];
  for (auto current = position; current < rows; ++current) {
    row = sorted_rows[current];
    if (row < 0 || static_cast<std::uint64_t>(row) >= rows ||
        group_labels[row] != group) {
      break;
    }
    if (cugeo::geometry::cudf::detail::postgres_float8_accum(count, sum, sum_of_squares,
                                                    values[row])) {
      atomicCAS(status, kAverageOk, kAverageFiniteOverflow);
    }
  }
  counts[group] = count;
  sums[group] = sum;
  sum_squares[group] = sum_of_squares;
}

struct nonzero_average_group {
  double const* counts;

  __device__ bool operator()(std::int32_t group) const
  {
    return counts[group] != 0.0;
  }
};

__global__ void finalize_selected(
    double const* counts, double const* sums, std::uint64_t groups,
    std::int32_t const* selected_groups, std::uint64_t selected_count,
    double* averages, std::uint32_t* status)
{
  auto const output = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (output >= selected_count) return;
  auto const selected_group = selected_groups[output];
  if (selected_group < 0 ||
      static_cast<std::uint64_t>(selected_group) >= groups) {
    atomicCAS(status, kAverageOk, kAverageInvalidState);
    return;
  }
  auto const group = static_cast<std::uint64_t>(selected_group);
  auto const count = counts[group];
  if (count == 0.0) {
    atomicCAS(status, kAverageOk, kAverageMissingValue);
    return;
  }
  if (!(count > 0.0) || isinf(count) || isnan(count)) {
    atomicCAS(status, kAverageOk, kAverageInvalidState);
    return;
  }
  averages[output] = cugeo::geometry::cudf::detail::postgres_float8_average(count, sums[group]);
}

constexpr std::uint32_t kThreads = 256;

std::uint32_t blocks(std::uint64_t rows)
{
  return static_cast<std::uint32_t>((rows + kThreads - 1) / kThreads);
}

}

namespace {

template <typename Key>
__global__ void find_adjacent_equal(Key const* sorted, std::uint64_t rows,
                                    std::uint32_t* repeated)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index + 1 < rows && sorted[index] == sorted[index + 1]) *repeated = 1;
}

template <typename Key>
cudaError_t sort_keys(void* scratch, std::size_t& bytes, void const* keys,
                      void* sorted, std::uint64_t rows, cudaStream_t stream)
{
  return cub::DeviceRadixSort::SortKeys(
      scratch, bytes, static_cast<Key const*>(keys), static_cast<Key*>(sorted),
      static_cast<std::int64_t>(rows), 0, int(sizeof(Key) * 8), stream);
}

cudaError_t sort_keys_by_width(std::uint32_t width, void* scratch,
                               std::size_t& bytes, void const* keys,
                               void* sorted, std::uint64_t rows,
                               cudaStream_t stream)
{
  switch (width) {
    case 1: return sort_keys<std::uint8_t>(scratch, bytes, keys, sorted, rows, stream);
    case 2: return sort_keys<std::uint16_t>(scratch, bytes, keys, sorted, rows, stream);
    case 4: return sort_keys<std::uint32_t>(scratch, bytes, keys, sorted, rows, stream);
    case 8: return sort_keys<std::uint64_t>(scratch, bytes, keys, sorted, rows, stream);
    default: return cudaErrorInvalidValue;
  }
}

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_key_repetition_scratch(
    std::uint32_t width, std::uint64_t rows, std::uint64_t* scratch_bytes,
    void* stream) noexcept
{
  if (stream == nullptr || scratch_bytes == nullptr ||
      (width != 1 && width != 2 && width != 4 && width != 8)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows > static_cast<std::uint64_t>(
                 std::numeric_limits<std::int64_t>::max()) / 8) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  std::size_t required{};
  auto const* placeholder = reinterpret_cast<void const*>(std::uintptr_t{256});
  auto const result = sort_keys_by_width(
      width, nullptr, required, placeholder,
      reinterpret_cast<void*>(std::uintptr_t{512}), rows,
      static_cast<cudaStream_t>(stream));
  (void)cudaGetLastError();
  if (result != cudaSuccess) return cuda_status(result);
  *scratch_bytes = static_cast<std::uint64_t>(required);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_find_knn_key_repetition(
    void const* keys, std::uint32_t width, std::uint64_t rows, void* sorted,
    std::uint32_t* repeated, void* scratch, std::uint64_t scratch_bytes,
    void* stream) noexcept
{
  std::uint64_t required{};
  auto const query =
      cugeo_geometry_cudf_query_knn_key_repetition_scratch(width, rows, &required, stream);
  if (query != CUGEO_GEOMETRY_CUDF_SUCCESS) return query;
  if (repeated == nullptr || scratch_bytes < required ||
      (rows != 0 && (keys == nullptr || sorted == nullptr ||
                     (required != 0 && scratch == nullptr)))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  (void)cudaGetLastError();
  if (auto const failed = cudaMemsetAsync(repeated, 0, sizeof(*repeated), cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  if (rows < 2) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  auto available = static_cast<std::size_t>(scratch_bytes);
  if (auto const failed = sort_keys_by_width(width, scratch, available, keys, sorted, rows,
                                             cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  switch (width) {
    case 1:
      find_adjacent_equal<<<blocks(rows), kThreads, 0, cuda_stream>>>(
          static_cast<std::uint8_t const*>(sorted), rows, repeated);
      break;
    case 2:
      find_adjacent_equal<<<blocks(rows), kThreads, 0, cuda_stream>>>(
          static_cast<std::uint16_t const*>(sorted), rows, repeated);
      break;
    case 4:
      find_adjacent_equal<<<blocks(rows), kThreads, 0, cuda_stream>>>(
          static_cast<std::uint32_t const*>(sorted), rows, repeated);
      break;
    default:
      find_adjacent_equal<<<blocks(rows), kThreads, 0, cuda_stream>>>(
          static_cast<std::uint64_t const*>(sorted), rows, repeated);
      break;
  }
  return cuda_status(cudaGetLastError());
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_fill_knn_identity_labels(
    std::int32_t* labels, std::uint64_t rows, void* stream) noexcept
{
  if (stream == nullptr || (rows != 0 && labels == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows > static_cast<std::uint64_t>(
                 std::numeric_limits<std::int32_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  (void)cudaGetLastError();
  auto result = cudaSuccess;
  if (rows != 0) {
    result = cub::DeviceTransform::Transform(
        thrust::make_counting_iterator(std::int32_t{0}), labels,
        static_cast<std::int64_t>(rows), ::cuda::std::identity{},
        static_cast<cudaStream_t>(stream));
  }
  auto const launched = cudaGetLastError();
  return cuda_status(result != cudaSuccess ? result : launched);
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_fill_knn_page_ordinals(
    std::int64_t* ordinals, std::uint64_t rows, void* stream) noexcept
{
  if (stream == nullptr || (rows != 0 && ordinals == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  (void)cudaGetLastError();
  auto result = cudaSuccess;
  if (rows != 0) {
    result = cub::DeviceTransform::Transform(
      thrust::make_counting_iterator(std::uint64_t{0}), ordinals, rows,
      ordinal{}, static_cast<cudaStream_t>(stream));
  }
  auto const launched = cudaGetLastError();
  return cuda_status(result != cudaSuccess ? result : launched);
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_validate_knn_page_rows(
    std::uint64_t const* query_rows, std::uint64_t const* target_rows,
    std::uint64_t rows, std::uint64_t query_row_count,
    std::uint64_t target_row_count, std::uint32_t* status,
    void* stream) noexcept
{
  if (stream == nullptr || status == nullptr ||
      (rows != 0 && (query_rows == nullptr || target_rows == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  (void)cudaGetLastError();
  if (rows != 0) {
    validate_page_rows<<<blocks(rows), kThreads, 0,
                         static_cast<cudaStream_t>(stream)>>>(
        query_rows, target_rows, rows, query_row_count, target_row_count,
        status);
  }
  return cuda_status(cudaGetLastError());
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_validate_knn_selected_domain_ownership(
    std::uint64_t const* query_rows, std::uint64_t rows,
    std::uint32_t domain_ordinal, std::uint32_t* owners,
    std::uint32_t* status, void* stream) noexcept
{
  if (stream == nullptr || domain_ordinal == 0 || owners == nullptr ||
      status == nullptr || (rows != 0 && query_rows == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  (void)cudaGetLastError();
  if (rows != 0) {
    validate_selected_domain_ownership<<<
        blocks(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        query_rows, rows, domain_ordinal, owners, status);
  }
  return cuda_status(cudaGetLastError());
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_gather_knn_seed_groups(
    std::uint64_t const* seed_rows, std::uint64_t seed_count,
    std::int32_t const* group_labels, std::uint64_t query_rows,
    std::uint64_t groups, std::int32_t* seed_groups,
    std::uint32_t* status, void* stream) noexcept
{
  if (stream == nullptr || status == nullptr || groups == 0 ||
      (seed_count != 0 &&
       (seed_rows == nullptr || group_labels == nullptr ||
        seed_groups == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (seed_count > query_rows ||
      groups > static_cast<std::uint64_t>(
                   std::numeric_limits<std::int32_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  (void)cudaGetLastError();
  if (seed_count != 0) {
    gather_seed_groups<<<blocks(seed_count), kThreads, 0,
                         static_cast<cudaStream_t>(stream)>>>(
        seed_rows, seed_count, group_labels, query_rows, groups, seed_groups,
        status);
  }
  return cuda_status(cudaGetLastError());
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_ordered_postgresql_float8_average(
    std::int32_t const* sorted_rows, std::int32_t const* group_labels,
    double const* values, std::uint64_t rows, std::uint64_t groups,
    double* counts, double* sums, double* sum_squares,
    std::uint32_t* status, void* stream) noexcept
{
  if (stream == nullptr || groups == 0 || counts == nullptr ||
      sums == nullptr || sum_squares == nullptr || status == nullptr ||
      (rows != 0 && (sorted_rows == nullptr || group_labels == nullptr ||
                     values == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  (void)cudaGetLastError();
  if (rows != 0) {
    ordered_average_transition<<<blocks(rows), kThreads, 0,
                                 static_cast<cudaStream_t>(stream)>>>(
        sorted_rows, group_labels, values, rows, groups, counts, sums,
        sum_squares, status);
  }
  return cuda_status(cudaGetLastError());
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_query_select_postgresql_float8_average_scratch(
    std::uint64_t groups, std::uint64_t* scratch_bytes,
    void* stream) noexcept
{
  if (stream == nullptr || scratch_bytes == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  // Every selected ID must remain representable in libcudf's Int32 row
  // domain. Keep the public extent 64-bit and reject exactly at that boundary
  // before narrowing either the counting iterator or the CUB item count.
  if (groups >
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  std::size_t required{};
  auto const result = cub::DeviceSelect::If(
      nullptr, required,
      thrust::make_counting_iterator(std::int32_t{0}),
      static_cast<std::int32_t*>(nullptr),
      static_cast<std::uint64_t*>(nullptr), static_cast<std::int64_t>(groups),
      nonzero_average_group{nullptr}, static_cast<cudaStream_t>(stream));
  (void)cudaGetLastError();
  if (result != cudaSuccess) return cuda_status(result);
  *scratch_bytes = static_cast<std::uint64_t>(required);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_select_postgresql_float8_average_groups(
    double const* counts, std::uint64_t groups,
    std::int32_t* selected_groups, std::uint64_t* selected_count,
    void* scratch, std::uint64_t scratch_bytes, void* stream) noexcept
{
  if (stream == nullptr || selected_count == nullptr ||
      (groups != 0 && (counts == nullptr || selected_groups == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  std::uint64_t required{};
  auto const query = cugeo_geometry_cudf_query_select_postgresql_float8_average_scratch(
      groups, &required, stream);
  if (query != CUGEO_GEOMETRY_CUDF_SUCCESS) return query;
  if (scratch_bytes < required || (required != 0 && scratch == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  auto available = static_cast<std::size_t>(scratch_bytes);
  (void)cudaGetLastError();
  auto const result = cub::DeviceSelect::If(
      scratch, available,
      thrust::make_counting_iterator(std::int32_t{0}), selected_groups,
      selected_count, static_cast<std::int64_t>(groups),
      nonzero_average_group{counts}, static_cast<cudaStream_t>(stream));
  auto const launched = cudaGetLastError();
  return cuda_status(result != cudaSuccess ? result : launched);
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_launch_finalize_selected_postgresql_float8_average(
    double const* counts, double const* sums, std::uint64_t groups,
    std::int32_t const* selected_groups, std::uint64_t selected_count,
    double* averages, std::uint32_t* status, void* stream) noexcept
{
  if (stream == nullptr || status == nullptr || selected_count > groups ||
      (selected_count != 0 &&
       (counts == nullptr || sums == nullptr || selected_groups == nullptr ||
        averages == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (groups >
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  (void)cudaGetLastError();
  if (selected_count != 0) {
    finalize_selected<<<blocks(selected_count), kThreads, 0,
                        static_cast<cudaStream_t>(stream)>>>(
        counts, sums, groups, selected_groups, selected_count, averages,
        status);
  }
  return cuda_status(cudaGetLastError());
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_retain_knn_bound_page(
    std::uint64_t const* query_rows, double const* bounds,
    std::uint64_t rows, std::uint64_t expected_first,
    std::uint64_t const* selected, std::uint64_t domain_rows,
    std::uint64_t query_row_count, bool lower_bounds, bool negate,
    double* scores, std::uint32_t* status, void* stream) noexcept
{
  if (stream == nullptr || status == nullptr ||
      (selected == nullptr && domain_rows != query_row_count) ||
      expected_first > domain_rows || rows > domain_rows - expected_first ||
      (rows != 0 &&
       (query_rows == nullptr || bounds == nullptr || scores == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  (void)cudaGetLastError();
  if (rows != 0) {
    retain_bound_page<<<blocks(rows), kThreads, 0,
                        static_cast<cudaStream_t>(stream)>>>(
        query_rows, bounds, rows, expected_first, selected, query_row_count,
        lower_bounds, negate, scores, status);
  }
  return cuda_status(cudaGetLastError());
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_demote_knn_rows(
    std::uint64_t const* rows, std::uint64_t count,
    std::uint64_t query_row_count, double* scores, std::uint32_t* status,
    void* stream) noexcept
{
  if (stream == nullptr || status == nullptr ||
      (count != 0 && (rows == nullptr || scores == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  (void)cudaGetLastError();
  if (count != 0) {
    demote_rows<<<blocks(count), kThreads, 0,
                  static_cast<cudaStream_t>(stream)>>>(
        rows, count, query_row_count, scores, status);
  }
  return cuda_status(cudaGetLastError());
}

namespace {

constexpr std::size_t kScratchAlignment = 256;

std::size_t align_scratch(std::size_t bytes)
{
  return (bytes + kScratchAlignment - 1) / kScratchAlignment *
         kScratchAlignment;
}

auto topk_environment(cudaStream_t stream)
{
  auto const requirements = ::cuda::execution::require(
      ::cuda::execution::determinism::not_guaranteed,
      ::cuda::execution::output_ordering::unsorted);
  return ::cuda::std::execution::env{::cuda::stream_ref{stream}, requirements};
}

// Seed scratch: the limit largest certificates, then the cutoff scalar, then
// one CCCL temporary region shared by the four sequential primitives.
struct SeedScratch final {
  std::size_t top_bytes{};
  std::size_t cutoff_offset{};
  std::size_t temporary_offset{};
  std::size_t temporary_bytes{};
  std::size_t total{};
};

cudaError_t seed_scratch_layout(std::uint64_t rows, std::uint64_t limit,
                                cudaStream_t stream, SeedScratch& layout)
{
  std::size_t topk{};
  std::size_t minimum{};
  std::size_t count{};
  std::size_t select{};
  // Size queries never dereference; nonnull placeholders keep every CCCL
  // entry point on its ordinary argument path.
  auto const* bounds = reinterpret_cast<double const*>(std::uintptr_t{256});
  auto* top = reinterpret_cast<double*>(std::uintptr_t{512});
  auto* scalar = reinterpret_cast<std::uint64_t*>(std::uintptr_t{768});
  if (auto const failed = cub::DeviceTopK::MaxKeys(
          nullptr, topk, bounds, top, rows, limit, topk_environment(stream));
      failed != cudaSuccess) return failed;
  if (auto const failed = cub::DeviceReduce::Reduce(
          nullptr, minimum, top, top, static_cast<std::int64_t>(limit),
          ::cuda::minimum<>{}, std::numeric_limits<double>::infinity(), stream);
      failed != cudaSuccess) return failed;
  if (auto const failed = cub::DeviceReduce::Sum(
          nullptr, count,
          thrust::make_transform_iterator(bounds, CountAtLeastCutoff{}),
          scalar, static_cast<std::int64_t>(rows), stream);
      failed != cudaSuccess) return failed;
  if (auto const failed = cub::DeviceSelect::If(
          nullptr, select, thrust::make_counting_iterator(std::uint64_t{0}),
          scalar, scalar, static_cast<std::int64_t>(rows), AtLeastCutoff{},
          stream);
      failed != cudaSuccess) return failed;
  layout.top_bytes = align_scratch(limit * sizeof(double));
  layout.cutoff_offset = layout.top_bytes;
  layout.temporary_offset = layout.cutoff_offset + kScratchAlignment;
  layout.temporary_bytes = std::max({topk, minimum, count, select});
  layout.total = layout.temporary_offset + layout.temporary_bytes;
  return cudaSuccess;
}

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_upper_seed_scratch(
    std::uint64_t rows, std::uint64_t limit, std::uint64_t* scratch_bytes,
    void* stream) noexcept
{
  if (stream == nullptr || scratch_bytes == nullptr || limit == 0 ||
      limit > rows) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (rows > static_cast<std::uint64_t>(
                 std::numeric_limits<std::int64_t>::max()) / sizeof(double)) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  SeedScratch layout{};
  if (auto const failed = seed_scratch_layout(
          rows, limit, static_cast<cudaStream_t>(stream), layout);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  *scratch_bytes = layout.total;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_count_knn_upper_seed_candidates(
    double const* upper_bounds, std::uint64_t rows, std::uint64_t limit,
    std::uint64_t* candidate_count, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept
{
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  SeedScratch layout{};
  if (stream == nullptr || upper_bounds == nullptr ||
      candidate_count == nullptr || scratch == nullptr || limit == 0 ||
      limit > rows) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (auto const failed = seed_scratch_layout(rows, limit, cuda_stream, layout);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  if (scratch_bytes < layout.total) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  auto* base = static_cast<unsigned char*>(scratch);
  auto* top = reinterpret_cast<double*>(base);
  auto* cutoff = reinterpret_cast<double*>(base + layout.cutoff_offset);
  auto* temporary = base + layout.temporary_offset;
  (void)cudaGetLastError();
  auto available = layout.temporary_bytes;
  if (auto const failed = cub::DeviceTopK::MaxKeys(temporary, available, upper_bounds, top, rows,
                                                   limit, topk_environment(cuda_stream));
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  available = layout.temporary_bytes;
  if (auto const failed = cub::DeviceReduce::Reduce(
          temporary, available, top, cutoff, static_cast<std::int64_t>(limit),
          ::cuda::minimum<>{}, std::numeric_limits<double>::infinity(), cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  available = layout.temporary_bytes;
  auto const result = cub::DeviceReduce::Sum(
      temporary, available,
      thrust::make_transform_iterator(upper_bounds,
                                      CountAtLeastCutoff{cutoff}),
      candidate_count, static_cast<std::int64_t>(rows), cuda_stream);
  auto const launched = cudaGetLastError();
  return cuda_status(result != cudaSuccess ? result : launched);
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_select_knn_upper_seed_candidates(
    double const* upper_bounds, std::uint64_t rows, std::uint64_t limit,
    std::uint64_t candidates, std::uint64_t* candidate_rows,
    double* candidate_bounds, std::uint64_t* selected_count, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept
{
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  SeedScratch layout{};
  if (stream == nullptr || upper_bounds == nullptr ||
      candidate_rows == nullptr || candidate_bounds == nullptr ||
      selected_count == nullptr || scratch == nullptr || limit == 0 ||
      limit > rows || candidates < limit || candidates > rows) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (auto const failed = seed_scratch_layout(rows, limit, cuda_stream, layout);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  if (scratch_bytes < layout.total) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  auto* base = static_cast<unsigned char*>(scratch);
  auto const* cutoff =
      reinterpret_cast<double const*>(base + layout.cutoff_offset);
  (void)cudaGetLastError();
  auto available = layout.temporary_bytes;
  // Stable selection keeps candidates in ascending row order.
  if (auto const failed = cub::DeviceSelect::If(base + layout.temporary_offset, available,
                                                thrust::make_counting_iterator(std::uint64_t{0}),
                                                candidate_rows, selected_count,
                                                static_cast<std::int64_t>(rows),
                                                AtLeastCutoff{upper_bounds, cutoff}, cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  gather_candidate_bounds<<<blocks(candidates), kThreads, 0, cuda_stream>>>(
      candidate_rows, candidates, upper_bounds, candidate_bounds);
  return cuda_status(cudaGetLastError());
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_select_knn_upper_survivors_scratch(
    std::uint64_t rows, std::uint64_t* scratch_bytes,
    void* stream) noexcept
{
  if (stream == nullptr || scratch_bytes == nullptr ||
      rows > static_cast<std::uint64_t>(
                 std::numeric_limits<std::int64_t>::max())) {
    return rows > static_cast<std::uint64_t>(
                      std::numeric_limits<std::int64_t>::max())
               ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
               : CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  std::size_t count{};
  std::size_t select{};
  auto const* flags = static_cast<std::uint8_t const*>(nullptr);
  auto* scalar = static_cast<std::uint64_t*>(nullptr);
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  auto failed = cub::DeviceReduce::Sum(
      nullptr, count, thrust::make_transform_iterator(flags, FlagCount{}), scalar,
      static_cast<std::int64_t>(rows), cuda_stream);
  if (failed == cudaSuccess) {
    failed = cub::DeviceSelect::Flagged(
        nullptr, select, thrust::make_counting_iterator(std::uint64_t{0}), flags, scalar,
        scalar, static_cast<std::int64_t>(rows), cuda_stream);
  }
  if (failed != cudaSuccess) {
    return cuda_status(failed);
  }
  *scratch_bytes = static_cast<std::uint64_t>(std::max(count, select));
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_classify_knn_upper_survivors(
    double const* upper_bounds, std::uint64_t rows,
    std::uint64_t const* sorted_seed_rows, std::uint64_t seed_count,
    double finite_threshold, std::uint8_t* flags,
    std::uint64_t* survivor_count, std::uint64_t* threshold_equal_count,
    void* scratch, std::uint64_t scratch_bytes, void* stream) noexcept
{
  if (stream == nullptr || survivor_count == nullptr ||
      threshold_equal_count == nullptr || seed_count > rows ||
      !isfinite(finite_threshold) ||
      (seed_count != 0 && sorted_seed_rows == nullptr) ||
      (rows != 0 && (upper_bounds == nullptr || flags == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  std::uint64_t required{};
  auto const query = cugeo_geometry_cudf_query_select_knn_upper_survivors_scratch(
      rows, &required, stream);
  if (query != CUGEO_GEOMETRY_CUDF_SUCCESS) return query;
  if (scratch_bytes < required || (required != 0 && scratch == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  auto const cuda_stream = static_cast<cudaStream_t>(stream);
  (void)cudaGetLastError();
  if (auto const failed = cudaMemsetAsync(threshold_equal_count, 0, sizeof(*threshold_equal_count),
                                          cuda_stream);
      failed != cudaSuccess) {
    return cuda_status(failed);
  }
  if (rows != 0) {
    classify_upper_survivors<<<blocks(rows), kThreads, 0, cuda_stream>>>(
        upper_bounds, rows, sorted_seed_rows, seed_count, finite_threshold,
        flags, threshold_equal_count);
    if (auto const failed = cudaGetLastError(); failed != cudaSuccess) return cuda_status(failed);
  }
  auto available = static_cast<std::size_t>(scratch_bytes);
  auto const result = cub::DeviceReduce::Sum(
      scratch, available, thrust::make_transform_iterator(flags, FlagCount{}),
      survivor_count, static_cast<std::int64_t>(rows), cuda_stream);
  auto const launched = cudaGetLastError();
  return cuda_status(result != cudaSuccess ? result : launched);
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_select_knn_upper_survivors(
    std::uint8_t const* flags, std::uint64_t rows,
    std::uint64_t* selected_rows, std::uint64_t* selected_count,
    void* scratch, std::uint64_t scratch_bytes, void* stream) noexcept
{
  if (stream == nullptr || selected_count == nullptr ||
      (rows != 0 && (flags == nullptr || selected_rows == nullptr))) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  std::uint64_t required{};
  auto const query = cugeo_geometry_cudf_query_select_knn_upper_survivors_scratch(
      rows, &required, stream);
  if (query != CUGEO_GEOMETRY_CUDF_SUCCESS) return query;
  if (scratch_bytes < required || (required != 0 && scratch == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  (void)cudaGetLastError();
  auto available = static_cast<std::size_t>(scratch_bytes);
  auto const result = cub::DeviceSelect::Flagged(
      scratch, available, thrust::make_counting_iterator(std::uint64_t{0}),
      flags, selected_rows, selected_count, static_cast<std::int64_t>(rows),
      static_cast<cudaStream_t>(stream));
  auto const launched = cudaGetLastError();
  return cuda_status(result != cudaSuccess ? result : launched);
}
