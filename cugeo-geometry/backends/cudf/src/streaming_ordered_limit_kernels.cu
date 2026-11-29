// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "streaming_ordered_limit_kernels.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_partition.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_topk.cuh>
#include <cub/version.cuh>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cuda/__execution/determinism.h>
#include <cuda/__execution/output_ordering.h>
#include <cuda/__execution/require.h>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>
#include <thrust/iterator/discard_iterator.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "CUB_DETAIL_DEBUG_ENABLE_SYNC changes asynchronous query execution semantics"
#endif

namespace cugeo::geometry::cudf::detail {
namespace {

// The NULL rank and the value rank order a row; `row` rides along. Every
// byte is written, so no copy reads an uninitialized one.
struct RankedRow final {
  std::uint64_t value_rank{};
  std::uint8_t null_rank{};
  std::uint8_t padding[3]{};
  ::cudf::size_type row{};
};
static_assert(sizeof(RankedRow) == 16);

// The radix key of a pass over a column with NULLs.
struct RankDecomposer final {
  __host__ __device__ ::cuda::std::tuple<std::uint8_t&, std::uint64_t&>
  operator()(RankedRow& value) const
  {
    return {value.null_rank, value.value_rank};
  }
};

// The radix key of a pass over a column without NULLs, whose NULL ranks are
// all 0: radix passes over them would not narrow the candidates.
struct ValueRankDecomposer final {
  __host__ __device__ ::cuda::std::tuple<std::uint64_t&>
  operator()(RankedRow& value) const
  {
    return {value.value_rank};
  }
};

__host__ __device__ bool rank_less(RankedRow const& left,
                                   RankedRow const& right)
{
  return left.null_rank < right.null_rank ||
         (left.null_rank == right.null_rank &&
          left.value_rank < right.value_rank);
}

__host__ __device__ bool rank_equal(RankedRow const& left,
                                    RankedRow const& right)
{
  return left.null_rank == right.null_rank &&
         left.value_rank == right.value_rank;
}

struct RankMaximum final {
  __device__ RankedRow operator()(RankedRow const& left,
                                  RankedRow const& right) const
  {
    return rank_less(left, right) ? right : left;
  }
};

struct RankLessThanBoundary final {
  RankedRow const* boundary{};

  __device__ bool operator()(RankedRow const& value) const
  {
    return rank_less(value, *boundary);
  }
};

struct RankEqualsBoundary final {
  RankedRow const* boundary{};

  __device__ bool operator()(RankedRow const& value) const
  {
    return rank_equal(value, *boundary);
  }
};

__device__ std::uint64_t normalized_float(double value)
{
  auto bits = static_cast<std::uint64_t>(__double_as_longlong(value));
  auto const magnitude = bits & UINT64_C(0x7fffffffffffffff);
  auto const exponent = magnitude & UINT64_C(0x7ff0000000000000);
  auto const significand = magnitude & UINT64_C(0x000fffffffffffff);
  if (exponent == UINT64_C(0x7ff0000000000000) && significand != 0) {
    // libcudf orders all NaNs after every non-NaN value in ascending order.
    return UINT64_MAX;
  }
  if (magnitude == 0) bits = 0;  // -0.0 and +0.0 compare equivalent.
  return (bits & UINT64_C(0x8000000000000000)) != 0
           ? ~bits
           : bits ^ UINT64_C(0x8000000000000000);
}

// A 128-bit key is ordered by two passes: its signed high word, then its
// unsigned low word.
enum class KeyPart : std::uint8_t { kWhole, kHigh, kLow };

template <typename Value>
__device__ std::uint64_t value_rank(Value value, KeyPart part)
{
  constexpr auto sign = UINT64_C(0x8000000000000000);
  if constexpr (std::is_same_v<Value, double>) {
    return normalized_float(value);
  } else if constexpr (std::is_same_v<Value, bool>) {
    return value ? 1 : 0;
  } else if constexpr (std::is_same_v<Value, __int128_t>) {
    return part == KeyPart::kHigh ? static_cast<std::uint64_t>(value >> 64) ^ sign
                                  : static_cast<std::uint64_t>(value);
  } else {
    auto const bits = static_cast<std::uint64_t>(value);
    return std::numeric_limits<Value>::is_signed ? bits ^ sign : bits;
  }
}

template <typename Value>
__global__ void normalize_ranked_rows(Value const* values,
                                      ::cudf::bitmask_type const* validity,
                                      ::cudf::size_type validity_offset,
                                      ::cudf::size_type rows, KeyPart part,
                                      bool descending, bool null_first,
                                      bool initialize_rows,
                                      RankedRow* ranked)
{
  auto const index = static_cast<::cudf::size_type>(blockIdx.x * blockDim.x +
                                                  threadIdx.x);
  if (index >= rows) return;
  RankedRow ranks{};
  ranks.row = initialize_rows ? index : ranked[index].row;
  auto const valid = validity == nullptr ||
                     ::cudf::bit_is_set(validity, validity_offset + ranks.row);
  ranks.null_rank = valid == null_first ? 1 : 0;
  if (valid) {
    auto const rank = value_rank(values[ranks.row], part);
    ranks.value_rank = descending ? ~rank : rank;
  }
  ranked[index] = ranks;
}

__global__ void append_row_indices(RankedRow const* ranked,
                                   ::cudf::size_type rows,
                                   ::cudf::size_type* output)
{
  auto const index = static_cast<::cudf::size_type>(blockIdx.x * blockDim.x +
                                                  threadIdx.x);
  if (index < rows) output[index] = ranked[index].row;
}

// Positions 0..rows-1.
__global__ void sequence_rows(::cudf::size_type rows, ::cudf::size_type* output)
{
  auto const index = static_cast<::cudf::size_type>(blockIdx.x * blockDim.x +
                                                  threadIdx.x);
  if (index < rows) output[index] = index;
}

// `output[i]` = the row of the i-th entry of `order` (indices into `ranks`).
__global__ void ordered_row_indices(RankedRow const* ranks,
                                    ::cudf::size_type const* order,
                                    ::cudf::size_type rows,
                                    ::cudf::size_type* output)
{
  auto const index = static_cast<::cudf::size_type>(blockIdx.x * blockDim.x +
                                                  threadIdx.x);
  if (index < rows) output[index] = ranks[order[index]].row;
}

// Lexicographic order of entries over `passes` rank arrays of `rows` entries
// each, pass-major.
struct PassOrder final {
  RankedRow const* ranks{};
  std::size_t passes{};
  ::cudf::size_type rows{};

  __device__ bool operator()(::cudf::size_type left, ::cudf::size_type right) const
  {
    for (std::size_t pass = 0; pass < passes; ++pass) {
      auto const& x = ranks[pass * rows + left];
      auto const& y = ranks[pass * rows + right];
      if (rank_less(x, y)) return true;
      if (rank_less(y, x)) return false;
    }
    return false;
  }
};

template <typename Kernel, typename... Args>
void launch_rows(Kernel kernel, ::cudf::size_type rows, ::cuda::stream_ref stream,
                 char const* subject, Args... args)
{
  if (rows == 0) return;
  constexpr unsigned threads = 256;
  auto const blocks = static_cast<unsigned>(
      (static_cast<std::uint64_t>(rows) + threads - 1) / threads);
  (void)cudaGetLastError();
  kernel<<<blocks, threads, 0, stream.get()>>>(args...);
  require_cuda(cudaGetLastError(), subject);
}

struct KeyPass final {
  ::cudf::column_view column;
  KeyPart part{KeyPart::kWhole};
  bool descending{};
  bool null_first{};
  // An unknown NULL count counts as NULLs.
  bool nulls{};
};

// The representation each supported key type orders by: its own value for
// the integer, BOOL8, date, timestamp, duration and one-scale decimal
// columns stage frames hold, and normalized_float for FLOAT64.
template <typename Visit>
bool visit_representation(::cudf::type_id id, Visit&& visit)
{
  switch (id) {
    case ::cudf::type_id::BOOL8: visit(bool{}); return true;
    case ::cudf::type_id::INT32:
    case ::cudf::type_id::TIMESTAMP_DAYS: visit(std::int32_t{}); return true;
    case ::cudf::type_id::INT64:
    case ::cudf::type_id::TIMESTAMP_MILLISECONDS:
    case ::cudf::type_id::TIMESTAMP_MICROSECONDS:
    case ::cudf::type_id::DURATION_MILLISECONDS:
    case ::cudf::type_id::DURATION_MICROSECONDS:
    case ::cudf::type_id::DECIMAL64: visit(std::int64_t{}); return true;
    case ::cudf::type_id::UINT64: visit(std::uint64_t{}); return true;
    case ::cudf::type_id::FLOAT64: visit(double{}); return true;
    case ::cudf::type_id::DECIMAL128: visit(__int128_t{}); return true;
    default: return false;
  }
}

bool supported_type(::cudf::type_id id) noexcept
{
  return visit_representation(id, [](auto) {});
}

void normalize(KeyPass const& pass, ::cudf::size_type rows, bool initialize_rows,
               RankedRow* output, ::cuda::stream_ref stream)
{
  auto const& column = pass.column;
  auto const mask = column.nullable() ? column.null_mask() : nullptr;
  auto const offset = column.offset();
  auto const launched = visit_representation(column.type().id(), [&](auto value) {
    using Value = decltype(value);
    launch_rows(normalize_ranked_rows<Value>, rows, stream,
                "normalize ordered-limit key", column.data<Value>(), mask, offset,
                rows, pass.part, pass.descending, pass.null_first,
                initialize_rows, output);
  });
  if (!launched) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "unsupported boundary ordered-limit key");
  }
}

std::size_t checked_bytes(::cudf::size_type rows, std::size_t width)
{
  if (rows < 0 || static_cast<std::size_t>(rows) >
                    std::numeric_limits<std::size_t>::max() / width) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "boundary ordered-limit workspace");
  }
  return static_cast<std::size_t>(rows) * width;
}

std::vector<KeyPass> passes_of(::cudf::table_view const& values,
                               std::span<OrderedLimitKey const> keys)
{
  std::vector<KeyPass> passes;
  for (auto const& key : keys) {
    auto const& column = values.column(key.column_index);
    // libcudf applies null precedence before reversing a descending column.
    // Our normalized key always selects ascending ranks, so translate that
    // pair to the actual SQL-facing NULL placement.
    auto const null_first =
        key.direction == ::cudf::order::ASCENDING
          ? key.null_precedence == ::cudf::null_order::BEFORE
          : key.null_precedence == ::cudf::null_order::AFTER;
    auto const descending = key.direction == ::cudf::order::DESCENDING;
    auto const nulls = column.nullable() && column.null_count() != 0;
    if (column.type().id() == ::cudf::type_id::DECIMAL128) {
      passes.push_back({column, KeyPart::kHigh, descending, null_first, nulls});
      passes.push_back({column, KeyPart::kLow, descending, null_first, nulls});
    } else {
      passes.push_back({column, KeyPart::kWhole, descending, null_first, nulls});
    }
  }
  return passes;
}

}

struct BoundaryOrderedLimitScratch::Impl final {
  // The rows the first key pass ranks, and the rows it leaves equal to the
  // boundary.
  std::array<rmm::device_buffer, 2> ranked;
  // Per-pass ranks and positions of the rows a device sort orders.
  rmm::device_buffer pass_ranks;
  rmm::device_buffer order;
  rmm::device_buffer top;
  rmm::device_buffer boundary;
  rmm::device_buffer counts;
  rmm::device_buffer temporary;
  std::optional<rmm::device_async_resource_ref> resource;
  cudaStream_t stream{};
  bool bound_stream{};

  void bind(rmm::device_async_resource_ref requested,
            ::cuda::stream_ref requested_stream)
  {
    if (!resource.has_value()) {
      resource = requested;
    } else if (*resource != requested) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "ordered-limit query resource changed");
    }
    if (!bound_stream) {
      stream = requested_stream.get();
      bound_stream = true;
    } else if (stream != requested_stream.get()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "ordered-limit execution stream changed");
    }
  }

  void reserve(rmm::device_buffer& buffer, std::size_t bytes,
               ::cuda::stream_ref stream,
               BoundaryOrderedLimitTelemetry& telemetry)
  {
    if (buffer.capacity() >= bytes) return;
    buffer = rmm::device_buffer{bytes, stream, *resource};
    ++telemetry.scratch_allocations;
  }

  // Orders `rows` entries by `passes` on the device and writes the rows of
  // the first `take` to `output`. With `source`, entry i is the row
  // `source[i].row`; without, it is row i.
  void order_rows(RankedRow const* source, ::cudf::size_type rows,
                  std::span<KeyPass const> passes, ::cudf::size_type take,
                  ::cudf::size_type* output, ::cuda::stream_ref stream,
                  BoundaryOrderedLimitTelemetry& telemetry)
  {
    if (take == 0) return;
    reserve(pass_ranks,
            checked_bytes(rows, sizeof(RankedRow) * passes.size()), stream,
            telemetry);
    reserve(order, checked_bytes(rows, sizeof(::cudf::size_type)), stream,
            telemetry);
    auto* ranks = static_cast<RankedRow*>(pass_ranks.data());
    auto* indices = static_cast<::cudf::size_type*>(order.data());
    for (std::size_t pass = 0; pass < passes.size(); ++pass) {
      auto* pass_rows = ranks + pass * static_cast<std::size_t>(rows);
      if (source != nullptr) {
        require_cuda(cudaMemcpyAsync(pass_rows, source,
                                     static_cast<std::size_t>(rows) *
                                         sizeof(RankedRow),
                                     cudaMemcpyDeviceToDevice, stream.get()),
                     "copy ordered-limit tied rows");
      }
      normalize(passes[pass], rows, source == nullptr, pass_rows, stream);
    }
    launch_rows(sequence_rows, rows, stream, "number ordered-limit rows",
                rows, indices);
    PassOrder const compare{ranks, passes.size(), rows};
    std::size_t sort_bytes{};
    require_cuda(cub::DeviceMergeSort::StableSortKeys(nullptr, sort_bytes, indices,
                                                rows, compare, stream.get()),
                 "size CCCL ordered-limit stable sort");
    reserve(temporary, sort_bytes, stream, telemetry);
    require_cuda(cub::DeviceMergeSort::StableSortKeys(temporary.data(), sort_bytes,
                                                indices, rows, compare,
                                                stream.get()),
                 "run CCCL ordered-limit stable sort");
    launch_rows(ordered_row_indices, take, stream, "append ordered rows",
                ranks, indices, take, output);
  }
};

BoundaryOrderedLimitScratch::BoundaryOrderedLimitScratch()
    : impl_(std::make_unique<Impl>())
{
}

BoundaryOrderedLimitScratch::~BoundaryOrderedLimitScratch() = default;
BoundaryOrderedLimitScratch::BoundaryOrderedLimitScratch(
    BoundaryOrderedLimitScratch&&) noexcept = default;
BoundaryOrderedLimitScratch& BoundaryOrderedLimitScratch::operator=(
    BoundaryOrderedLimitScratch&&) noexcept = default;

std::uint64_t BoundaryOrderedLimitScratch::release() noexcept
{
  std::uint64_t bytes{};
  auto const free = [&](rmm::device_buffer& buffer) {
    bytes += buffer.capacity();
    buffer = rmm::device_buffer{};
  };
  for (auto& buffer : impl_->ranked) free(buffer);
  free(impl_->pass_ranks);
  free(impl_->order);
  free(impl_->top);
  free(impl_->boundary);
  free(impl_->counts);
  free(impl_->temporary);
  return bytes;
}

bool boundary_ordered_limit_supports(
    ::cudf::table_view const& values,
    std::span<OrderedLimitKey const> keys) noexcept
{
#if CUB_VERSION < 300400
  // CCCL 3.3 provides scalar DeviceTopK but not the custom-decomposer
  // overload used to preserve the full null tag plus 64-bit value domain.
  // Keep the repository's declared 3.3 compatibility through the exact
  // execute_ordered_limit fallback instead of compressing either key domain.
  (void)values;
  (void)keys;
  return false;
#else
  if (values.num_columns() == 0 || keys.empty()) return false;
  for (auto const& key : keys) {
    if (key.column_index < 0 || key.column_index >= values.num_columns() ||
        !supported_type(values.column(key.column_index).type().id())) {
      return false;
    }
  }
  return true;
#endif
}

std::unique_ptr<::cudf::column> BoundaryOrderedLimitScratch::select(
    ::cudf::table_view const& values,
    std::span<OrderedLimitKey const> keys, ::cudf::size_type limit,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    BoundaryOrderedLimitTelemetry& telemetry)
{
#if CUB_VERSION < 300400
  (void)values;
  (void)keys;
  (void)limit;
  (void)stream;
  (void)resource;
  (void)telemetry;
  throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                    "boundary ordered-limit requires CCCL 3.4");
#else
  if (!boundary_ordered_limit_supports(values, keys) || limit <= 0 ||
      values.num_rows() <= limit) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "boundary ordered-limit selection contract");
  }
  impl_->bind(resource, stream);
  ++telemetry.selection_calls;
  auto const rows = values.num_rows();
  auto const passes = passes_of(values, keys);
  for (auto& buffer : impl_->ranked) {
    impl_->reserve(buffer, checked_bytes(rows, sizeof(RankedRow)), stream,
                   telemetry);
  }
  impl_->reserve(impl_->top, checked_bytes(limit, sizeof(RankedRow)), stream,
                 telemetry);
  impl_->reserve(impl_->boundary, sizeof(RankedRow), stream, telemetry);
  impl_->reserve(impl_->counts, 2 * sizeof(::cudf::size_type), stream,
                 telemetry);

  auto output = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT32}, limit,
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  auto* selected = output->mutable_view().data<::cudf::size_type>();
  auto* active = static_cast<RankedRow*>(impl_->ranked[0].data());
  auto* equal = static_cast<RankedRow*>(impl_->ranked[1].data());
  auto* top = static_cast<RankedRow*>(impl_->top.data());
  auto* boundary = static_cast<RankedRow*>(impl_->boundary.data());
  auto* counts = static_cast<::cudf::size_type*>(impl_->counts.data());
  auto const requirements = ::cuda::execution::require(
      ::cuda::execution::determinism::not_guaranteed,
      ::cuda::execution::output_ordering::unsorted);
  auto const topk_env = ::cuda::std::execution::env{stream, requirements};

  normalize(passes.front(), rows, true, active, stream);
  // `top` holds the `limit` least first-key ranks until the boundary
  // reduction has read them, then the rows strictly below the boundary:
  // those are among the `limit` least, and the boundary row is too, so fewer
  // than `limit` of them exist.
  auto const min_keys = [&](void* temporary, std::size_t& bytes) {
    return passes.front().nulls
             ? cub::DeviceTopK::MinKeys(temporary, bytes, active, top, rows,
                                        limit, RankDecomposer{}, topk_env)
             : cub::DeviceTopK::MinKeys(temporary, bytes, active, top, rows,
                                        limit, ValueRankDecomposer{},
                                        topk_env);
  };
  std::size_t topk_bytes{};
  require_cuda(min_keys(nullptr, topk_bytes), "size CCCL ordered-limit top-k");
  std::size_t reduce_bytes{};
  require_cuda(cub::DeviceReduce::Reduce(nullptr, reduce_bytes, top, boundary,
                                         limit, RankMaximum{}, RankedRow{},
                                         stream.get()),
               "size CCCL ordered-limit boundary reduction");
  auto rejected = thrust::make_discard_iterator();
  std::size_t partition_bytes{};
  require_cuda(cub::DevicePartition::If(
                   nullptr, partition_bytes, active, top, equal, rejected,
                   counts, rows, RankLessThanBoundary{boundary},
                   RankEqualsBoundary{boundary}, stream.get()),
               "size CCCL ordered-limit stable partition");
  impl_->reserve(impl_->temporary,
                 std::max({topk_bytes, reduce_bytes, partition_bytes}), stream,
                 telemetry);
  require_cuda(min_keys(impl_->temporary.data(), topk_bytes),
               "run CCCL ordered-limit top-k");
  require_cuda(cub::DeviceReduce::Reduce(impl_->temporary.data(), reduce_bytes,
                                         top, boundary, limit, RankMaximum{},
                                         RankedRow{}, stream.get()),
               "run CCCL ordered-limit boundary reduction");
  require_cuda(cub::DevicePartition::If(
                   impl_->temporary.data(), partition_bytes, active, top,
                   equal, rejected, counts, rows,
                   RankLessThanBoundary{boundary},
                   RankEqualsBoundary{boundary}, stream.get()),
               "run CCCL ordered-limit stable partition");

  // The one host read of a selection: the partition's counts size the
  // launches that follow.
  std::array<::cudf::size_type, 2> host_counts{};
  require_cuda(cudaMemcpyAsync(host_counts.data(), counts, sizeof(host_counts),
                               cudaMemcpyDeviceToHost, stream.get()),
               "copy ordered-limit partition counts");
  require_cuda(cudaStreamSynchronize(stream.get()),
               "synchronize ordered-limit partition counts");
  ++telemetry.host_reads;
  auto const strict_rows = host_counts[0];
  auto const equal_rows = host_counts[1];
  if (strict_rows < 0 || equal_rows <= 0 || strict_rows >= limit ||
      equal_rows > rows - strict_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "ordered-limit boundary partition counts");
  }
  launch_rows(append_row_indices, strict_rows, stream,
              "append strict ordered-limit rows", top, strict_rows, selected);
  auto const remaining = limit - strict_rows;
  if (equal_rows <= remaining || passes.size() == 1) {
    // Without a later key, any of the rows the first key ties completes the
    // limit.
    launch_rows(append_row_indices, std::min(equal_rows, remaining), stream,
                "append boundary ordered-limit rows", equal,
                std::min(equal_rows, remaining), selected + strict_rows);
  } else {
    // The later keys order the tied rows on the device.
    impl_->order_rows(equal, equal_rows,
                      std::span<KeyPass const>{passes}.subspan(1), remaining,
                      selected + strict_rows, stream, telemetry);
  }
  return output;
#endif
}

std::unique_ptr<::cudf::column> BoundaryOrderedLimitScratch::order(
    ::cudf::table_view const& values,
    std::span<OrderedLimitKey const> keys, ::cudf::size_type limit,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
    BoundaryOrderedLimitTelemetry& telemetry)
{
  if (!boundary_ordered_limit_supports(values, keys) || limit < 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "boundary ordered-limit order contract");
  }
  impl_->bind(resource, stream);
  ++telemetry.order_calls;
  auto const rows = values.num_rows();
  auto const take = std::min(limit, rows);
  auto output = ::cudf::make_numeric_column(
      ::cudf::data_type{::cudf::type_id::INT32}, take,
      ::cudf::mask_state::UNALLOCATED, stream, resource);
  auto const passes = passes_of(values, keys);
  impl_->order_rows(nullptr, rows, passes, take,
                    output->mutable_view().data<::cudf::size_type>(), stream,
                    telemetry);
  return output;
}

}
