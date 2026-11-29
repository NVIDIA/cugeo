// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_window_kernels.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cub/device/device_for.cuh>
#include <cuda/atomic>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>

namespace cugeo::geometry::cudf::detail::stage::window {
namespace {

using Index = ::cudf::size_type;

template <typename Op>
void bulk(Index rows, Op op, ::cuda::stream_ref stream, char const* subject) {
  if (rows == 0) return;
  require_cuda(cub::DeviceFor::Bulk(static_cast<std::int64_t>(rows), op, stream.get()), subject);
}

std::unique_ptr<::cudf::column> make(::cudf::type_id type, Index rows, ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr) {
  return ::cudf::make_fixed_width_column(::cudf::data_type{type}, rows, ::cudf::mask_state::UNALLOCATED,
                                       stream, mr);
}

rmm::device_uvector<Index> upload(std::vector<Index> const& values, ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr) {
  rmm::device_uvector<Index> device(values.size(), stream, mr);
  if (!values.empty()) {
    require_cuda(cudaMemcpyAsync(device.data(), values.data(), values.size() * sizeof(Index),
                                 cudaMemcpyHostToDevice, stream.get()),
                 "window group offsets");
  }
  return device;
}

// Row `row`'s group among `groups` groups starting at offsets[0..groups).
struct Groups final {
  Index const* offsets;
  Index groups;
  Index* label;
  Index* start;
  Index* end;
  __device__ void operator()(std::int64_t row) const {
    Index low = 0;
    Index high = groups;  // offsets[low] <= row < offsets[high]
    while (high - low > 1) {
      auto const middle = low + (high - low) / 2;
      if (offsets[middle] <= row) {
        low = middle;
      } else {
        high = middle;
      }
    }
    label[row] = low;
    start[row] = offsets[low];
    end[row] = offsets[low + 1];
  }
};

// Each row's frame [start, end) inside its partition [low, high). ROWS
// offsets move the row; a RANGE or GROUPS CURRENT ROW bound is the row's
// peer group; a GROUPS offset moves the peer group (peer label g, groups
// starting at peer_offsets[g]) within the partition's groups.
struct Bounds final {
  Index const* partition_start;
  Index const* partition_end;
  Index const* peer;
  Index const* peer_offsets;
  FrameUnit unit;
  FrameBound start_bound;
  FrameBound end_bound;
  Index* start;
  Index* end;
  // Offsets above INT64_MAX are refused at plan build; an offset beyond
  // `limit` steps (rows or groups) leaves the partition.
  __device__ static bool beyond(std::uint64_t offset, std::int64_t limit) {
    return offset > static_cast<std::uint64_t>(limit);
  }
  // The first row of the frame's first (`end`: one past its last) row or
  // group for a `bound` that moves it.
  __device__ std::int64_t moved(std::int64_t row, FrameBound const& bound, bool past,
                                std::int64_t low, std::int64_t high) const {
    auto const preceding = bound.kind == FrameBoundKind::kPreceding;
    if (unit == FrameUnit::kGroups) {
      std::int64_t const group = peer[row];
      std::int64_t const first = peer[low];
      std::int64_t const last = peer[high - 1];
      if (preceding) {
        if (beyond(bound.offset, group - first)) return low;
        return peer_offsets[group - static_cast<std::int64_t>(bound.offset) + (past ? 1 : 0)];
      }
      if (beyond(bound.offset, last - group)) return high;
      return peer_offsets[group + static_cast<std::int64_t>(bound.offset) + (past ? 1 : 0)];
    }
    auto const at = row + (past ? 1 : 0);
    if (preceding) {
      return beyond(bound.offset, at - low) ? low : at - static_cast<std::int64_t>(bound.offset);
    }
    return beyond(bound.offset, high - at) ? high : at + static_cast<std::int64_t>(bound.offset);
  }
  __device__ void operator()(std::int64_t row) const {
    std::int64_t const low = partition_start[row];
    std::int64_t const high = partition_end[row];
    auto const peers = unit != FrameUnit::kRows;
    std::int64_t first = low;
    switch (start_bound.kind) {
      case FrameBoundKind::kUnboundedPreceding: first = low; break;
      case FrameBoundKind::kCurrentRow: first = peers ? peer_offsets[peer[row]] : row; break;
      case FrameBoundKind::kPreceding:
      case FrameBoundKind::kFollowing: first = moved(row, start_bound, false, low, high); break;
      case FrameBoundKind::kUnboundedFollowing: first = high; break;
    }
    std::int64_t last = high;  // exclusive
    switch (end_bound.kind) {
      case FrameBoundKind::kUnboundedPreceding: last = low; break;
      case FrameBoundKind::kCurrentRow: last = peers ? peer_offsets[peer[row] + 1] : row + 1; break;
      case FrameBoundKind::kPreceding:
      case FrameBoundKind::kFollowing: last = moved(row, end_bound, true, low, high); break;
      case FrameBoundKind::kUnboundedFollowing: last = high; break;
    }
    if (last < first) last = first;
    start[row] = static_cast<Index>(first);
    end[row] = static_cast<Index>(last);
  }
};

struct Ranking final {
  WindowKind kind;
  Index const* partition_start;
  Index const* partition_end;
  Index const* peer;
  Index const* peer_start;
  Index const* peer_end;
  std::int64_t* integer;
  double* real;
  __device__ void operator()(std::int64_t row) const {
    auto const first = partition_start[row];
    auto const count = static_cast<std::int64_t>(partition_end[row]) - first;
    auto const rank = static_cast<std::int64_t>(peer_start[row]) - first + 1;
    switch (kind) {
      case WindowKind::kRowNumber: integer[row] = row - first + 1; break;
      case WindowKind::kRank: integer[row] = rank; break;
      case WindowKind::kDenseRank:
        integer[row] = static_cast<std::int64_t>(peer[row]) - peer[first] + 1;
        break;
      case WindowKind::kPercentRank:
        real[row] = count > 1 ? static_cast<double>(rank - 1) / static_cast<double>(count - 1)
                              : 0.0;
        break;
      case WindowKind::kCumeDist:
        real[row] = static_cast<double>(static_cast<std::int64_t>(peer_end[row]) - first) /
                    static_cast<double>(count);
        break;
      default: break;
    }
  }
};

// PostgreSQL's window_ntile: the first total % buckets buckets hold one row
// more than the others; more buckets than rows put each row in its own.
struct Ntile final {
  Index const* partition_start;
  Index const* partition_end;
  std::int32_t const* buckets;
  ::cudf::bitmask_type const* valid;
  std::int32_t* output;
  int* invalid;
  __device__ void operator()(std::int64_t row) const {
    if (valid != nullptr && !::cudf::bit_is_set(valid, static_cast<Index>(row))) {
      output[row] = 0;
      return;
    }
    auto const k = static_cast<std::int64_t>(buckets[row]);
    if (k <= 0) {
      ::cuda::atomic_ref<int, ::cuda::thread_scope_device>{*invalid}.store(1, ::cuda::memory_order_relaxed);
      output[row] = 0;
      return;
    }
    auto const first = static_cast<std::int64_t>(partition_start[row]);
    auto const total = static_cast<std::int64_t>(partition_end[row]) - first;
    auto const position = row - first;
    auto const size = total / k;
    auto const larger = total % k;
    auto const head = larger * (size + 1);
    output[row] = static_cast<std::int32_t>(
        position < head ? position / (size + 1) + 1 : larger + (position - head) / size + 1);
  }
};

struct Offsets final {
  Index const* partition_start;
  Index const* partition_end;
  std::int64_t offset;
  bool lead;
  Index rows;
  Index* target;
  bool* inside;
  __device__ void operator()(std::int64_t row) const {
    auto const value = lead ? row + offset : row - offset;
    auto const in = value >= partition_start[row] && value < partition_end[row];
    target[row] = in ? static_cast<Index>(value) : rows;
    inside[row] = in;
  }
};

struct Pick final {
  Index const* start;
  Index const* end;
  bool last;
  Index rows;
  Index* output;
  __device__ void operator()(std::int64_t row) const {
    output[row] = end[row] > start[row] ? (last ? end[row] - 1 : start[row]) : rows;
  }
};

// libcudf's variable rolling window reads rows [row - preceding + 1,
// row + following] of a frame [start, end); an empty frame reads none.
struct Extents final {
  Index const* start;
  Index const* end;
  Index* preceding;
  Index* following;
  __device__ void operator()(std::int64_t row) const {
    auto const first = static_cast<std::int64_t>(start[row]);
    auto const last = end[row] > start[row] ? static_cast<std::int64_t>(end[row]) : first;
    preceding[row] = static_cast<Index>(row - first + 1);
    following[row] = static_cast<Index>(last - 1 - row);
  }
};

struct Counts final {
  Index const* start;
  Index const* end;
  std::int64_t* output;
  __device__ void operator()(std::int64_t row) const {
    output[row] = static_cast<std::int64_t>(end[row]) - start[row];
  }
};

template <typename T>
struct Differences final {
  T const* prefix;
  Index const* start;
  Index const* end;
  T* output;
  __device__ void operator()(std::int64_t row) const {
    auto const first = start[row];
    auto const last = end[row];
    if (last <= first) {
      output[row] = T{0};
      return;
    }
    output[row] = prefix[last - 1] - (first > 0 ? prefix[first - 1] : T{0});
  }
};

struct Reversed final {
  Index const* labels;
  Index partitions;
  Index rows;
  Index* output;
  __device__ void operator()(std::int64_t row) const {
    output[row] = partitions - 1 - labels[rows - 1 - row];
  }
};

struct Infinite final {
  double const* values;
  ::cudf::bitmask_type const* valid;
  Index offset;
  std::int64_t* output;
  __device__ void operator()(std::int64_t row) const {
    auto const present =
        valid == nullptr || ::cudf::bit_is_set(valid, static_cast<Index>(row) + offset);
    output[row] = present && !isfinite(values[row]) ? 1 : 0;
  }
};

struct Overflowed final {
  double const* sums;
  std::int64_t const* counts;
  std::int64_t const* infinite;
  int* flag;
  __device__ void operator()(std::int64_t row) const {
    if (counts[row] > 0 && infinite[row] == 0 && !isfinite(sums[row])) {
      ::cuda::atomic_ref<int, ::cuda::thread_scope_device>{*flag}.store(1, ::cuda::memory_order_relaxed);
    }
  }
};

struct Zeros final {
  double const* values;
  ::cudf::bitmask_type const* valid;
  Index offset;
  Index* output;
  __device__ void operator()(std::int64_t row) const {
    auto const present =
        valid == nullptr || ::cudf::bit_is_set(valid, static_cast<Index>(row) + offset);
    output[row] = present && values[row] == 0.0 ? static_cast<Index>(row) : -1;
  }
};

// A frame with a zero holds a non-NULL value, so its extreme is not NULL: the
// validity of `extremes` need not be read (a NULL row's frame has no zero,
// and its value is left as it is).
struct SignZeros final {
  double* extremes;
  double const* values;
  Index const* last_zero;
  Index const* start;
  Index const* end;
  __device__ void operator()(std::int64_t row) const {
    if (end[row] <= start[row]) return;
    if (extremes[row] != 0.0) return;
    auto const zero = last_zero[end[row] - 1];
    if (zero >= start[row]) extremes[row] = values[zero];
  }
};

// Row `row`'s side entry at `bin` among `planes` planes of `rows` rows
// (side row plane * rows + row), at most one per row.
struct BinParts final {
  std::int32_t const* bins;
  ::cudf::bitmask_type const* valid;
  __int128_t const* low;
  __int128_t const* high;
  Index rows;
  Index planes;
  std::int32_t bin;
  __int128_t* out_low;
  __int128_t* out_high;
  std::int64_t* present;
  __device__ void operator()(std::int64_t row) const {
    out_low[row] = 0;
    out_high[row] = 0;
    present[row] = 0;
    for (Index plane = 0; plane < planes; ++plane) {
      auto const at = static_cast<Index>(static_cast<std::int64_t>(plane) * rows + row);
      if ((valid == nullptr || ::cudf::bit_is_set(valid, at)) && bins[at] == bin) {
        out_low[row] = low[at];
        out_high[row] = high[at];
        present[row] = 1;
        return;
      }
    }
  }
};

Index const* data(std::unique_ptr<::cudf::column> const& column) {
  return column->view().data<Index>();
}

}

WindowRows window_rows(std::vector<Index> const& partition_offsets,
                       std::vector<Index> const& peer_offsets, Index rows,
                       ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (partition_offsets.empty() || peer_offsets.empty() || partition_offsets.back() != rows ||
      peer_offsets.back() != rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window group offsets");
  }
  WindowRows result;
  result.rows = rows;
  result.partitions = static_cast<Index>(partition_offsets.size() - 1);
  auto groups = [&](std::vector<Index> const& offsets, std::unique_ptr<::cudf::column>& label,
                    std::unique_ptr<::cudf::column>& start, std::unique_ptr<::cudf::column>& end) {
    label = make(::cudf::type_id::INT32, rows, stream, mr);
    start = make(::cudf::type_id::INT32, rows, stream, mr);
    end = make(::cudf::type_id::INT32, rows, stream, mr);
    auto device = upload(offsets, stream, mr);
    bulk(rows,
         Groups{device.data(), static_cast<Index>(offsets.size() - 1),
                label->mutable_view().data<Index>(), start->mutable_view().data<Index>(),
                end->mutable_view().data<Index>()},
         stream, "window group extents");
    return device;
  };
  groups(partition_offsets, result.partition, result.partition_start, result.partition_end);
  auto peers = groups(peer_offsets, result.peer, result.peer_start, result.peer_end);
  auto const size = static_cast<Index>(peers.size());
  result.peer_offsets = std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::INT32}, size,
                                                       peers.release(), rmm::device_buffer{}, 0);
  return result;
}

std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>> frame_bounds(
    WindowRows const& rows, WindowSpec const& function, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto start = make(::cudf::type_id::INT32, rows.rows, stream, mr);
  auto end = make(::cudf::type_id::INT32, rows.rows, stream, mr);
  bulk(rows.rows,
       Bounds{data(rows.partition_start), data(rows.partition_end), data(rows.peer),
              data(rows.peer_offsets), function.unit, function.start, function.end,
              start->mutable_view().data<Index>(), end->mutable_view().data<Index>()},
       stream, "window frame bounds");
  return {std::move(start), std::move(end)};
}

std::unique_ptr<::cudf::column> ranking(WindowKind kind, WindowRows const& rows,
                                      ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr) {
  auto const real = kind == WindowKind::kPercentRank || kind == WindowKind::kCumeDist;
  auto result = make(real ? ::cudf::type_id::FLOAT64 : ::cudf::type_id::INT64, rows.rows, stream, mr);
  auto view = result->mutable_view();
  bulk(rows.rows,
       Ranking{kind, data(rows.partition_start), data(rows.partition_end), data(rows.peer),
               data(rows.peer_start), data(rows.peer_end),
               real ? nullptr : view.data<std::int64_t>(), real ? view.data<double>() : nullptr},
       stream, "window ranking");
  return result;
}

std::unique_ptr<::cudf::column> ntile(WindowRows const& rows, ::cudf::column_view buckets,
                                    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (buckets.size() != rows.rows || buckets.offset() != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window ntile buckets");
  }
  auto result = make(::cudf::type_id::INT32, rows.rows, stream, mr);
  // Static: RMM may read a device_scalar's initial value when the stream
  // reaches its copy, after this frame is gone.
  static constexpr int clear = 0;
  rmm::device_scalar<int> invalid(clear, stream);
  bulk(rows.rows,
       Ntile{data(rows.partition_start), data(rows.partition_end), buckets.data<std::int32_t>(),
             buckets.nullable() ? buckets.null_mask() : nullptr,
             result->mutable_view().data<std::int32_t>(), invalid.data()},
       stream, "window ntile");
  if (invalid.value(stream) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT, "argument of ntile must be greater than zero");
  }
  if (buckets.nullable() && buckets.null_count() > 0) {
    result->set_null_mask(::cudf::copy_bitmask(buckets, stream, mr), buckets.null_count());
  }
  return result;
}

std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>> offset_rows(
    WindowRows const& rows, std::uint64_t offset, bool lead, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto target = make(::cudf::type_id::INT32, rows.rows, stream, mr);
  auto inside = make(::cudf::type_id::BOOL8, rows.rows, stream, mr);
  // An offset beyond every partition reads no row.
  auto const bounded = static_cast<std::int64_t>(
      offset > static_cast<std::uint64_t>(rows.rows) ? static_cast<std::uint64_t>(rows.rows) + 1
                                                     : offset);
  bulk(rows.rows,
       Offsets{data(rows.partition_start), data(rows.partition_end), bounded, lead, rows.rows,
               target->mutable_view().data<Index>(), inside->mutable_view().data<bool>()},
       stream, "window offset rows");
  return {std::move(target), std::move(inside)};
}

std::unique_ptr<::cudf::column> frame_pick(::cudf::column_view start, ::cudf::column_view end,
                                         bool last, Index rows, ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr) {
  auto result = make(::cudf::type_id::INT32, start.size(), stream, mr);
  bulk(start.size(),
       Pick{start.data<Index>(), end.data<Index>(), last, rows,
            result->mutable_view().data<Index>()},
       stream, "window frame pick");
  return result;
}

std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>> rolling_extents(
    ::cudf::column_view start, ::cudf::column_view end, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  auto preceding = make(::cudf::type_id::INT32, start.size(), stream, mr);
  auto following = make(::cudf::type_id::INT32, start.size(), stream, mr);
  bulk(start.size(),
       Extents{start.data<Index>(), end.data<Index>(), preceding->mutable_view().data<Index>(),
               following->mutable_view().data<Index>()},
       stream, "window rolling extents");
  return {std::move(preceding), std::move(following)};
}

std::unique_ptr<::cudf::column> frame_counts(::cudf::column_view start, ::cudf::column_view end,
                                           ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr) {
  auto result = make(::cudf::type_id::INT64, start.size(), stream, mr);
  bulk(start.size(),
       Counts{start.data<Index>(), end.data<Index>(), result->mutable_view().data<std::int64_t>()},
       stream, "window frame counts");
  return result;
}

std::unique_ptr<::cudf::column> frame_differences(::cudf::column_view prefix, ::cudf::column_view start,
                                                ::cudf::column_view end, ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr) {
  if (prefix.nullable() && prefix.null_count() > 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window prefix sums");
  }
  auto result = ::cudf::make_fixed_width_column(prefix.type(), prefix.size(),
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  switch (prefix.type().id()) {
    case ::cudf::type_id::INT64:
      bulk(prefix.size(),
           Differences<std::int64_t>{prefix.data<std::int64_t>(), start.data<Index>(),
                                     end.data<Index>(), result->mutable_view().data<std::int64_t>()},
           stream, "window frame sums");
      break;
    case ::cudf::type_id::DECIMAL128:
      bulk(prefix.size(),
           Differences<__int128_t>{prefix.data<__int128_t>(), start.data<Index>(),
                                   end.data<Index>(), result->mutable_view().data<__int128_t>()},
           stream, "window frame sums");
      break;
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window prefix sum type");
  }
  return result;
}

BinColumns bin_parts(::cudf::table_view side, Index rows, std::int32_t bin, ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr) {
  if (side.num_columns() != 3 || rows <= 0 || side.num_rows() % rows != 0 ||
      side.column(0).offset() != 0 || side.column(1).offset() != 0 ||
      side.column(2).offset() != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window NUMERIC side rows");
  }
  ::cudf::data_type const part{::cudf::type_id::DECIMAL128, 0};
  BinColumns out;
  out.low = ::cudf::make_fixed_width_column(part, rows, ::cudf::mask_state::UNALLOCATED, stream, mr);
  out.high = ::cudf::make_fixed_width_column(part, rows, ::cudf::mask_state::UNALLOCATED, stream, mr);
  out.present = make(::cudf::type_id::INT64, rows, stream, mr);
  auto const bins = side.column(0);
  bulk(rows,
       BinParts{bins.data<std::int32_t>(), bins.nullable() ? bins.null_mask() : nullptr,
                side.column(1).data<__int128_t>(), side.column(2).data<__int128_t>(), rows,
                side.num_rows() / rows, bin, out.low->mutable_view().data<__int128_t>(),
                out.high->mutable_view().data<__int128_t>(),
                out.present->mutable_view().data<std::int64_t>()},
       stream, "window NUMERIC bin parts");
  return out;
}

std::unique_ptr<::cudf::column> reversed_labels(::cudf::column_view labels, Index partitions,
                                              ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr) {
  auto result = make(::cudf::type_id::INT32, labels.size(), stream, mr);
  bulk(labels.size(),
       Reversed{labels.data<Index>(), partitions, labels.size(),
                result->mutable_view().data<Index>()},
       stream, "window reversed labels");
  return result;
}

std::unique_ptr<::cudf::column> infinite_flags(::cudf::column_view values, ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr) {
  if (values.type().id() != ::cudf::type_id::FLOAT64) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window infinite flags");
  }
  auto result = make(::cudf::type_id::INT64, values.size(), stream, mr);
  bulk(values.size(),
       Infinite{values.data<double>(), values.nullable() ? values.null_mask() : nullptr,
                values.offset(), result->mutable_view().data<std::int64_t>()},
       stream, "window infinite flags");
  return result;
}

bool sum_overflowed(::cudf::column_view sums, ::cudf::column_view counts, ::cudf::column_view infinite,
                    ::cuda::stream_ref stream) {
  // Static: RMM may read a device_scalar's initial value when the stream
  // reaches its copy, after this frame is gone.
  static constexpr int clear = 0;
  rmm::device_scalar<int> flag(clear, stream);
  bulk(sums.size(),
       Overflowed{sums.data<double>(), counts.data<std::int64_t>(),
                  infinite.data<std::int64_t>(), flag.data()},
       stream, "window sum overflow");
  return flag.value(stream) != 0;
}

std::unique_ptr<::cudf::column> zero_positions(::cudf::column_view values, ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr) {
  auto result = make(::cudf::type_id::INT32, values.size(), stream, mr);
  bulk(values.size(),
       Zeros{values.data<double>(), values.nullable() ? values.null_mask() : nullptr,
             values.offset(), result->mutable_view().data<Index>()},
       stream, "window zero positions");
  return result;
}

void sign_zero_extremes(::cudf::mutable_column_view extremes, ::cudf::column_view values,
                        ::cudf::column_view last_zero, ::cudf::column_view start,
                        ::cudf::column_view end, ::cuda::stream_ref stream) {
  bulk(extremes.size(),
       SignZeros{extremes.data<double>(), values.data<double>(), last_zero.data<Index>(),
                 start.data<Index>(), end.data<Index>()},
       stream, "window signed zero extremes");
}

}
