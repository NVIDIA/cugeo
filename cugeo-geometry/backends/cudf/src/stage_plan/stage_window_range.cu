// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Calendar-month offsets are not monotone near month ends; a partition-wise
// running maximum prevents frame bounds moving backward.

#include "stage_plan/stage_window_range.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "timestamp_interval.hpp"

#include <cub/device/device_for.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <cuda/functional>
#include <cuda/std/functional>
#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/partition.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

namespace cugeo::geometry::cudf::detail::stage::window {
namespace {

using Index = ::cudf::size_type;
using Wide = __int128_t;
using Magnitude = __uint128_t;

using timestamp_interval::Interval;
using timestamp_interval::ShiftError;
using timestamp_interval::kMicrosPerDay;
// Dates from 294277-01-01 (days since 1970-01-01) have no timestamp.
constexpr std::int32_t kDateEnd = 106'762'940;

template <typename Op>
void bulk(Index rows, Op op, ::cuda::stream_ref stream, char const* subject) {
  if (rows == 0) return;
  require_cuda(cub::DeviceFor::Bulk(static_cast<std::int64_t>(rows), op, stream.get()), subject);
}

// in_range's flags for one bound: subtract the offset from the current
// row's key (else add it), and whether a row is in range at or below the
// sum (else at or above it).
struct Direction final {
  bool sub;
  bool less;
};

// A key held exactly as a wide integer in comparison units (key units, a
// Decimal's coefficient, or microseconds for an interval): in_range is
// val - base compared with +-offset, computed without overflow.
struct ExactKeys final {
  Wide const* keys;
  __device__ static int compare(bool an, Magnitude am, bool bn, Magnitude bm) {
    an = an && am != 0;
    bn = bn && bm != 0;
    if (an != bn) return an ? -1 : 1;
    auto const c = am < bm ? -1 : (am > bm ? 1 : 0);
    return an ? -c : c;
  }
  __device__ bool in_range(Index val_row, Index base_row, Magnitude offset, Direction d) const {
    auto const val = keys[val_row];
    auto const base = keys[base_row];
    auto const below = val < base;
    auto const difference = below ? static_cast<Magnitude>(base) - static_cast<Magnitude>(val)
                                  : static_cast<Magnitude>(val) - static_cast<Magnitude>(base);
    auto const c = compare(below, difference, d.sub, offset);
    return d.less ? c <= 0 : c >= 0;
  }
};

// in_range_timestamp_interval (in_range_date_interval through midnight)
// over keys in microseconds: val compared with PostgreSQL's base +- offset.
// A sum PostgreSQL raises for counts as in range here; CalendarOverflow
// raises it when PostgreSQL evaluates that bound.
struct CalendarKeys final {
  Wide const* keys;
  __device__ bool in_range(Index val_row, Index base_row, Interval offset, Direction d) const {
    Wide sum;
    if (timestamp_interval::shift(keys[base_row], offset, d.sub, &sum) != ShiftError::kNone) {
      return true;
    }
    auto const val = keys[val_row];
    return d.less ? val <= sum : val >= sum;
  }
};

// in_range_float8_float8: NaN is above every number; +-Infinity offsets
// from infinite keys include every row; otherwise the rounded sum decides.
struct FloatKeys final {
  double const* keys;
  __device__ bool in_range(Index val_row, Index base_row, double offset, Direction d) const {
    auto const val = keys[val_row];
    auto const base = keys[base_row];
    if (isnan(val)) return isnan(base) ? true : !d.less;
    if (isnan(base)) return d.less;
    if (isinf(offset) && isinf(base) && (d.sub ? base > 0 : base < 0)) return true;
    auto const sum = d.sub ? __dsub_rn(base, offset) : __dadd_rn(base, offset);
    return d.less ? val <= sum : val >= sum;
  }
};

// The partition's non-NULL key run [first, last) of a row's partition.
struct Run final {
  Index first;
  Index last;
};

struct Rows final {
  ::cudf::bitmask_type const* valid;  // nullptr: no NULL key
  Index mask_offset;
  Index const* partition_start;
  Index const* partition_end;
  Index const* peer_start;
  Index const* peer_end;
  bool nulls_first;
  __device__ bool present(Index row) const {
    return valid == nullptr || ::cudf::bit_is_set(valid, row + mask_offset);
  }
  // NULL keys are one peer group at the partition's start or end.
  __device__ Run run(Index row) const {
    Run r{partition_start[row], partition_end[row]};
    if (nulls_first) {
      if (!present(r.first)) r.first = peer_end[r.first];
    } else if (!present(r.last - 1)) {
      r.last = peer_start[r.last - 1];
    }
    return r;
  }
};

// Each row's raw frame head (`start`) and tail (`end`, exclusive), before
// an empty frame is clamped: an offset bound's row is the first of the
// run in range (head) or past it (tail), the run's end when there is none;
// a NULL row's offset bounds are its peer group.
template <typename Keys, typename Offset>
struct Bounds final {
  Keys keys;
  Rows rows;
  FrameBoundKind start_kind;
  FrameBoundKind end_kind;
  Offset start_offset;
  Offset end_offset;
  Direction start_direction;
  Direction end_direction;
  Index* start;
  Index* end;
  __device__ Index search(Index row, Run run, Offset offset, Direction d, bool head) const {
    auto const first = thrust::counting_iterator<Index>(run.first);
    auto const last = thrust::counting_iterator<Index>(run.last);
    // partition_point: the first row where the predicate fails.
    return *thrust::partition_point(thrust::seq, first, last, [&](Index candidate) {
      auto const in = keys.in_range(candidate, row, offset, d);
      return head ? !in : in;
    });
  }
  __device__ void operator()(std::int64_t at) const {
    auto const row = static_cast<Index>(at);
    auto const run = rows.run(row);
    auto const present = rows.present(row);
    auto const bound = [&](FrameBoundKind kind, Offset offset, Direction d, bool head) -> Index {
      switch (kind) {
        case FrameBoundKind::kUnboundedPreceding: return rows.partition_start[row];
        case FrameBoundKind::kUnboundedFollowing: return rows.partition_end[row];
        case FrameBoundKind::kCurrentRow: return head ? rows.peer_start[row] : rows.peer_end[row];
        default:
          if (!present) return head ? rows.peer_start[row] : rows.peer_end[row];
          return search(row, run, offset, d, head);
      }
    };
    start[row] = bound(start_kind, start_offset, start_direction, true);
    end[row] = bound(end_kind, end_offset, end_direction, false);
  }
};

// The date/timestamp bound check of in_range_timestamp_interval: a non-NULL
// row whose key +- offset raises (it leaves the timestamp range, or the
// offset cannot be negated) raises when PostgreSQL evaluates that bound,
// which it does when its scan, resumed at the previous row's head (tail),
// has not passed the non-NULL run.
struct CalendarOverflow final {
  Wide const* keys;
  Rows rows;
  bool start_moves;
  bool end_moves;
  Interval start_offset;
  Interval end_offset;
  Direction start_direction;
  Direction end_direction;
  Index const* start;
  Index const* end;
  int* overflow;
  __device__ void operator()(std::int64_t at) const {
    auto const row = static_cast<Index>(at);
    if (!rows.present(row)) return;
    auto const run = rows.run(row);
    auto const first = row == rows.partition_start[row];
    auto const evaluated = [&](Index const* bounds) {
      return (first ? rows.partition_start[row] : bounds[row - 1]) < run.last;
    };
    auto const error = [&](Interval offset, Direction d) {
      Wide sum;
      return timestamp_interval::shift(keys[row], offset, d.sub, &sum);
    };
    auto reason = ShiftError::kNone;
    if (start_moves && evaluated(start)) reason = error(start_offset, start_direction);
    if (reason == ShiftError::kNone && end_moves && evaluated(end)) {
      reason = error(end_offset, end_direction);
    }
    if (reason != ShiftError::kNone) {
      ::cuda::atomic_ref<int, ::cuda::thread_scope_device>{*overflow}.store(
          static_cast<int>(reason), ::cuda::memory_order_relaxed);
    }
  }
};

struct Clamp final {
  Index const* start;
  Index* end;
  __device__ void operator()(std::int64_t row) const {
    if (end[row] < start[row]) end[row] = start[row];
  }
};

// The key in comparison units; dates out of the timestamp range flag.
template <typename T>
struct Widen final {
  T const* values;
  Wide unit;
  bool dates;
  Rows rows;
  Wide* keys;
  int* out_of_range;
  __device__ void operator()(std::int64_t row) const {
    auto const value = static_cast<Wide>(values[row]);
    keys[row] = value * unit;
    if (dates && value >= kDateEnd && rows.present(static_cast<Index>(row))) {
      ::cuda::atomic_ref<int, ::cuda::thread_scope_device>{*out_of_range}.store(
          1, ::cuda::memory_order_relaxed);
    }
  }
};

bool moves(FrameBound const& bound) noexcept {
  return bound.kind == FrameBoundKind::kPreceding || bound.kind == FrameBoundKind::kFollowing;
}

// in_range's flags of a bound (the head's or the tail's) under the sort
// direction: PRECEDING subtracts in ascending order, and descending order
// flips both flags.
Direction direction(FrameBound const& bound, bool head, bool descending) noexcept {
  Direction d{bound.kind == FrameBoundKind::kPreceding, !head};
  if (descending) {
    d.sub = !d.sub;
    d.less = !d.less;
  }
  return d;
}

[[noreturn]] void invalid_size() {
  throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                    "invalid preceding or following size in window function");
}

// A nonnegative offset's magnitude in the key's comparison units (`scale`
// fraction digits for a Decimal key; saturating), or invalid_size(), for
// a bound compared in direction `d`.
Magnitude exact_offset(WindowSpec const& function, FrameBound const& bound, std::int32_t scale,
                       Direction d) {
  if (!moves(bound)) return 0;
  if (function.range == RangeOffset::kNumeric) {
    auto const& value = bound.numeric;
    if (value.negative && value.coefficient != 0) invalid_size();
    // coefficient * 10^(exponent + scale), an exact multiple of a unit or
    // between two. A key difference k is whole units, so k <= +offset and
    // k >= -offset hold exactly for the offset rounded down, and
    // k >= +offset and k <= -offset (sub == less) for it rounded up.
    auto magnitude = value.coefficient;
    auto shift = static_cast<std::int64_t>(value.exponent) + scale;
    auto const max = std::numeric_limits<Magnitude>::max();
    for (; shift > 0 && magnitude != 0; --shift) {
      if (magnitude > max / 10) return max;
      magnitude *= 10;
    }
    auto fraction = false;
    for (; shift < 0 && magnitude != 0; ++shift) {
      fraction = fraction || magnitude % 10 != 0;
      magnitude /= 10;
    }
    if (fraction && d.sub == d.less) ++magnitude;
    return magnitude;
  }
  if (function.range == RangeOffset::kInterval) {
    // An interval key compares by span: a month is 30 days, a day 24 hours.
    auto const span = (static_cast<Wide>(bound.interval.months) * 30 + bound.interval.days) *
                          kMicrosPerDay +
                      static_cast<std::int64_t>(bound.offset);
    if (span < 0) invalid_size();
    return static_cast<Magnitude>(span);
  }
  auto const word = static_cast<std::int64_t>(bound.offset);
  if (word < 0) invalid_size();
  return static_cast<Magnitude>(word);
}

// An interval offset of a date or timestamp key, or invalid_size() when its
// span is negative.
Interval calendar_offset(WindowSpec const& function, FrameBound const& bound) {
  if (!moves(bound)) return {};
  static_cast<void>(exact_offset(function, bound, 0, Direction{}));
  return {bound.interval.months, bound.interval.days, static_cast<std::int64_t>(bound.offset)};
}

double float_offset(FrameBound const& bound) {
  if (!moves(bound)) return 0.0;
  double value;
  std::memcpy(&value, &bound.offset, sizeof(value));
  if (std::isnan(value) || value < 0) invalid_size();
  return value;
}

Rows rows_of(WindowRows const& rows, ::cudf::column_view keys, bool nulls_first) {
  return Rows{keys.nullable() ? keys.null_mask() : nullptr, keys.offset(),
              rows.partition_start->view().data<Index>(),
              rows.partition_end->view().data<Index>(), rows.peer_start->view().data<Index>(),
              rows.peer_end->view().data<Index>(), nulls_first};
}

// PostgreSQL resumes each row's head (tail) scan at the previous row's, so
// a bound is the running maximum of the rows' own bounds over the
// partition (PostgreSQL's in_range is monotone in the candidate row, so
// resuming finds the first row at or past the previous bound).
void resume(WindowRows const& rows, Index const* own, Index* bound, ::cuda::stream_ref stream,
            rmm::device_async_resource_ref mr) {
  if (rows.rows == 0) return;
  auto const* partition = rows.partition->view().data<Index>();
  std::size_t bytes = 0;
  require_cuda(cub::DeviceScan::InclusiveScanByKey(nullptr, bytes, partition, own, bound,
                                                   ::cuda::maximum<>{}, rows.rows,
                                                   ::cuda::std::equal_to<>{}, stream.get()),
               "window RANGE resume");
  rmm::device_buffer temp(bytes, stream, mr);
  require_cuda(cub::DeviceScan::InclusiveScanByKey(temp.data(), bytes, partition, own, bound,
                                                   ::cuda::maximum<>{}, rows.rows,
                                                   ::cuda::std::equal_to<>{}, stream.get()),
               "window RANGE resume");
}

}

std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>> range_frame_bounds(
    WindowRows const& rows, WindowSpec const& function, ::cudf::column_view keys, bool descending,
    bool nulls_first, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (keys.size() != rows.rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window RANGE keys");
  }
  auto start = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows.rows,
                                             ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto end = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows.rows,
                                           ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto* start_rows = start->mutable_view().data<Index>();
  auto* end_rows = end->mutable_view().data<Index>();
  // Each row's own bounds, before the running maximum.
  rmm::device_uvector<Index> own_start(static_cast<std::size_t>(rows.rows), stream, mr);
  rmm::device_uvector<Index> own_end(static_cast<std::size_t>(rows.rows), stream, mr);
  auto const sorted = rows_of(rows, keys, nulls_first);
  auto const start_direction = direction(function.start, true, descending);
  auto const end_direction = direction(function.end, false, descending);
  // in_range raises for a bad offset only when it compares two rows: when
  // some ordering key is not NULL.
  auto const compared = keys.null_count() < keys.size();
  auto const type = keys.type();
  // Static: RMM may read a device_scalar's initial value when the stream
  // reaches its copy, after this frame is gone.
  static constexpr int clear = 0;
  rmm::device_scalar<int> flag(clear, stream);
  // A calendar check of the bounds that need one, after the running maximum.
  std::optional<CalendarOverflow> calendar_check;
  if (function.range == RangeOffset::kFloat64) {
    if (type.id() != ::cudf::type_id::FLOAT64) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window RANGE key type");
    }
    auto const start_offset = compared ? float_offset(function.start) : 0.0;
    auto const end_offset = compared ? float_offset(function.end) : 0.0;
    bulk(rows.rows,
         Bounds<FloatKeys, double>{FloatKeys{keys.data<double>()}, sorted, function.start.kind,
                                   function.end.kind, start_offset, end_offset, start_direction,
                                   end_direction, own_start.data(), own_end.data()},
         stream, "window RANGE bounds");
  }
  // Exact keys: the comparison units (`scale` fraction digits of a Decimal,
  // microseconds of a date or timestamp in `unit` key units).
  std::int32_t scale = 0;
  Wide unit = 1;
  auto temporal = false;
  switch (type.id()) {
    case ::cudf::type_id::DECIMAL32:
    case ::cudf::type_id::DECIMAL64:
    case ::cudf::type_id::DECIMAL128: scale = -type.scale(); break;
    case ::cudf::type_id::TIMESTAMP_DAYS:
      unit = kMicrosPerDay;
      temporal = true;
      break;
    case ::cudf::type_id::TIMESTAMP_MILLISECONDS:
      unit = 1000;
      temporal = true;
      break;
    case ::cudf::type_id::TIMESTAMP_MICROSECONDS: temporal = true; break;
    case ::cudf::type_id::DURATION_MILLISECONDS: unit = 1000; break;
    default: break;
  }
  rmm::device_uvector<Wide> wide(
      function.range == RangeOffset::kFloat64 ? 0 : static_cast<std::size_t>(rows.rows), stream, mr);
  if (function.range != RangeOffset::kFloat64) {
    auto const dates = type.id() == ::cudf::type_id::TIMESTAMP_DAYS;
    auto const widen = [&](auto const* values) {
      using T = std::remove_cv_t<std::remove_pointer_t<decltype(values)>>;
      bulk(rows.rows, Widen<T>{values, unit, dates, sorted, wide.data(), flag.data()}, stream,
           "window RANGE keys");
    };
    switch (type.id()) {
      case ::cudf::type_id::INT32:
      case ::cudf::type_id::DECIMAL32:
      case ::cudf::type_id::TIMESTAMP_DAYS: widen(keys.data<std::int32_t>()); break;
      case ::cudf::type_id::INT64:
      case ::cudf::type_id::DECIMAL64:
      case ::cudf::type_id::TIMESTAMP_MILLISECONDS:
      case ::cudf::type_id::TIMESTAMP_MICROSECONDS:
      case ::cudf::type_id::DURATION_MILLISECONDS:
      case ::cudf::type_id::DURATION_MICROSECONDS: widen(keys.data<std::int64_t>()); break;
      case ::cudf::type_id::DECIMAL128: widen(keys.data<Wide>()); break;
      default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window RANGE key type");
    }
    if (dates && flag.value(stream) != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, "date out of range for timestamp");
    }
  }
  if (function.range != RangeOffset::kFloat64 && temporal) {
    if (function.range != RangeOffset::kInterval) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window RANGE offset type");
    }
    auto const start_offset = compared ? calendar_offset(function, function.start) : Interval{};
    auto const end_offset = compared ? calendar_offset(function, function.end) : Interval{};
    bulk(rows.rows,
         Bounds<CalendarKeys, Interval>{CalendarKeys{wide.data()}, sorted, function.start.kind,
                                        function.end.kind, start_offset, end_offset,
                                        start_direction, end_direction, own_start.data(),
                                        own_end.data()},
         stream, "window RANGE bounds");
    calendar_check = CalendarOverflow{wide.data(),     sorted,          moves(function.start),
                                      moves(function.end), start_offset, end_offset,
                                      start_direction, end_direction,   start_rows,
                                      end_rows,        flag.data()};
  } else if (function.range != RangeOffset::kFloat64) {
    auto const start_offset =
        compared ? exact_offset(function, function.start, scale, start_direction) : 0;
    auto const end_offset =
        compared ? exact_offset(function, function.end, scale, end_direction) : 0;
    bulk(rows.rows,
         Bounds<ExactKeys, Magnitude>{ExactKeys{wide.data()}, sorted, function.start.kind,
                                      function.end.kind, start_offset, end_offset,
                                      start_direction, end_direction, own_start.data(),
                                      own_end.data()},
         stream, "window RANGE bounds");
  }
  resume(rows, own_start.data(), start_rows, stream, mr);
  resume(rows, own_end.data(), end_rows, stream, mr);
  if (calendar_check.has_value()) {
    bulk(rows.rows, *calendar_check, stream, "window RANGE timestamp bounds");
    auto const reason = static_cast<ShiftError>(flag.value(stream));
    if (reason != ShiftError::kNone) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
                        reason == ShiftError::kIntervalOutOfRange ? "interval out of range"
                                                                  : "timestamp out of range");
    }
  }
  bulk(rows.rows, Clamp{start_rows, end_rows}, stream, "window RANGE clamp");
  return {std::move(start), std::move(end)};
}

}
