// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Prefix differences and block trees can change low bits of Float64 SUM/AVG
// relative to sequential accumulation.

#include "stage_plan/stage_window.hpp"

#include "api_boundary.hpp"
#include "stage_plan/stage_exact_sums.hpp"
#include "stage_plan/stage_window_blocks.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/rolling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <limits>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage::window {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

std::unique_ptr<::cudf::column> inclusive_sum(Env& env, ::cudf::column_view values) {
  return ::cudf::scan(values, *::cudf::make_sum_aggregation<::cudf::scan_aggregation>(),
                    ::cudf::scan_type::INCLUSIVE, ::cudf::null_policy::EXCLUDE, env.stream, env.mr);
}

// The non-NULL values in each frame (INT64).
std::unique_ptr<::cudf::column> valid_counts(Env& env, ::cudf::column_view values,
                                           ::cudf::column_view start, ::cudf::column_view end) {
  if (!values.has_nulls()) return frame_counts(start, end, env.stream, env.mr);
  auto const valid = ::cudf::is_valid(values, env.stream, env.mr);
  auto const ones = ::cudf::cast(valid->view(), ::cudf::data_type{::cudf::type_id::INT64}, env.stream,
                               env.mr);
  auto const prefix = inclusive_sum(env, ones->view());
  return frame_differences(prefix->view(), start, end, env.stream, env.mr);
}

// The exact sums of an Int32, Int64 or Decimal(p <= 18) column over each
// frame (DECIMAL128 at the value's scale; 0 for a frame without values).
std::unique_ptr<::cudf::column> exact_sums(Env& env, ::cudf::column_view values,
                                         ::cudf::column_view start, ::cudf::column_view end) {
  auto const scale = ::cudf::is_fixed_point(values.type()) ? values.type().scale() : 0;
  auto const wide = ::cudf::cast(values, ::cudf::data_type{::cudf::type_id::DECIMAL128, scale},
                               env.stream, env.mr);
  ::cudf::fixed_point_scalar<numeric::decimal128> zero(0, numeric::scale_type{scale}, true,
                                                     env.stream, env.mr);
  auto const filled = ::cudf::replace_nulls(wide->view(), zero, env.stream, env.mr);
  auto const prefix = inclusive_sum(env, filled->view());
  return frame_differences(prefix->view(), start, end, env.stream, env.mr);
}

enum class Run : std::uint8_t {
  kFromPartition,  // the frame starts at its partition's first row
  kPeers,          // RANGE CURRENT ROW .. CURRENT ROW: the peer group
  kToPartition,    // the frame ends at its partition's last row
  kRolling,        // a narrow ROWS frame: libcudf's variable rolling window
  kBlocks,         // any other frame: the block tree (stage_window_blocks.cu)
};

// The widest ROWS frame the rolling window reads: it costs O(frame) per row,
// the block tree O(log frame) with a larger constant; they cost about the
// same near 1000 rows (16M rows, shared GPU).
constexpr std::uint64_t kNarrowRows = 1024;

// The row count of a ROWS frame bounded on both sides by offsets or
// CURRENT ROW, when it is at most kNarrowRows.
bool narrow_rows(WindowSpec const& function) noexcept {
  if (function.unit != FrameUnit::kRows) return false;
  auto const position = [](FrameBound const& bound, std::int64_t& at) {
    switch (bound.kind) {
      case FrameBoundKind::kPreceding:
      case FrameBoundKind::kFollowing:
        if (bound.offset > kNarrowRows) return false;
        at = bound.kind == FrameBoundKind::kPreceding ? -static_cast<std::int64_t>(bound.offset)
                                                      : static_cast<std::int64_t>(bound.offset);
        return true;
      case FrameBoundKind::kCurrentRow: at = 0; return true;
      default: return false;
    }
  };
  std::int64_t first = 0;
  std::int64_t last = 0;
  return position(function.start, first) && position(function.end, last) &&
         last - first + 1 <= static_cast<std::int64_t>(kNarrowRows);
}

Run run_of(WindowSpec const& function) noexcept {
  if (function.start.kind == FrameBoundKind::kUnboundedPreceding) return Run::kFromPartition;
  if (function.unit != FrameUnit::kRows && function.start.kind == FrameBoundKind::kCurrentRow &&
      function.end.kind == FrameBoundKind::kCurrentRow) {
    return Run::kPeers;
  }
  if (function.end.kind == FrameBoundKind::kUnboundedFollowing) return Run::kToPartition;
  return narrow_rows(function) ? Run::kRolling : Run::kBlocks;
}

std::unique_ptr<::cudf::rolling_aggregation> rolling_aggregation(WindowKind kind) {
  switch (kind) {
    case WindowKind::kMin: return ::cudf::make_min_aggregation<::cudf::rolling_aggregation>();
    case WindowKind::kMax: return ::cudf::make_max_aggregation<::cudf::rolling_aggregation>();
    default: return ::cudf::make_sum_aggregation<::cudf::rolling_aggregation>();
  }
}

std::unique_ptr<::cudf::groupby_scan_aggregation> scan_aggregation(WindowKind kind) {
  switch (kind) {
    case WindowKind::kMin: return ::cudf::make_min_aggregation<::cudf::groupby_scan_aggregation>();
    case WindowKind::kMax: return ::cudf::make_max_aggregation<::cudf::groupby_scan_aggregation>();
    default: return ::cudf::make_sum_aggregation<::cudf::groupby_scan_aggregation>();
  }
}

// The running SUM (no NULLs: they were replaced by 0) or MIN/MAX of
// `values` within each group of the ascending `labels`, at every row; a
// MIN/MAX row is NULL until its group's first non-NULL value.
std::unique_ptr<::cudf::column> running(Env& env, WindowKind kind, ::cudf::column_view labels,
                                      ::cudf::column_view values) {
  ::cudf::groupby::groupby groups(::cudf::table_view{{labels}}, ::cudf::null_policy::EXCLUDE,
                                ::cudf::sorted::YES);
  std::unique_ptr<::cudf::table> filled;
  if (values.has_nulls()) {
    // A NULL repeats its group's preceding value: the running MIN/MAX is
    // unchanged by it, and a leading NULL stays NULL.
    std::vector<::cudf::replace_policy> const policy{::cudf::replace_policy::PRECEDING};
    filled = groups.replace_nulls(::cudf::table_view{{values}}, policy, env.stream, env.mr).second;
    values = filled->get_column(0).view();
  }
  std::vector<::cudf::groupby::scan_request> requests(1);
  requests[0].values = values;
  requests[0].aggregations.push_back(scan_aggregation(kind));
  auto scanned = groups.scan(requests, env.stream, env.mr);
  return std::move(scanned.second.front().results.front());
}

std::unique_ptr<::cudf::column> reversed(Env& env, ::cudf::column_view values) {
  auto table = ::cudf::reverse(::cudf::table_view{{values}}, env.stream, env.mr);
  return std::move(table->release().front());
}

}

std::unique_ptr<::cudf::column> null_where_empty(Env& env, std::unique_ptr<::cudf::column> column,
                                               ::cudf::column_view counts) {
  ::cudf::numeric_scalar<std::int64_t> zero(0, true, env.stream, env.mr);
  auto const present = ::cudf::binary_operation(counts, zero, ::cudf::binary_operator::NOT_EQUAL,
                                              ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                              env.mr);
  auto const null = ::cudf::make_default_constructed_scalar(column->type(), env.stream, env.mr);
  return ::cudf::copy_if_else(column->view(), *null, present->view(), env.stream, env.mr);
}

std::unique_ptr<::cudf::column> frame_reduce(Env& env, WindowSpec const& function,
                                           WindowRows const& rows, ::cudf::column_view values,
                                           ::cudf::column_view start, ::cudf::column_view end) {
  auto const at = [&](std::unique_ptr<::cudf::column> const& per_row, bool last) {
    auto const pick = frame_pick(start, end, last, rows.rows, env.stream, env.mr);
    auto table = ::cudf::gather(::cudf::table_view{{per_row->view()}}, pick->view(),
                              ::cudf::out_of_bounds_policy::NULLIFY, env.stream, env.mr);
    return std::move(table->release().front());
  };
  switch (run_of(function)) {
    case Run::kFromPartition:
      return at(running(env, function.kind, rows.partition->view(), values), true);
    case Run::kPeers:
      return at(running(env, function.kind, rows.peer->view(), values), true);
    case Run::kToPartition: {
      auto const labels =
          reversed_labels(rows.partition->view(), rows.partitions, env.stream, env.mr);
      auto const backwards = reversed(env, values);
      auto const scanned = running(env, function.kind, labels->view(), backwards->view());
      return at(reversed(env, scanned->view()), false);
    }
    case Run::kRolling: {
      auto const [preceding, following] = rolling_extents(start, end, env.stream, env.mr);
      return ::cudf::rolling_window(values, preceding->view(), following->view(), 1,
                                  *rolling_aggregation(function.kind), env.stream, env.mr);
    }
    case Run::kBlocks:
      if (function.kind == WindowKind::kMin || function.kind == WindowKind::kMax) {
        return block_extremes(values, function.kind == WindowKind::kMax, start, end, env.stream,
                              env.mr);
      }
      return block_sums(values, start, end, env.stream, env.mr);
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window frame run");
}

std::unique_ptr<::cudf::column> frame_aggregate(Env& env, WindowSpec const& function,
                                              Frame const& sorted, WindowRows const& rows,
                                              ::cudf::column_view start, ::cudf::column_view end) {
  if (function.kind == WindowKind::kCountRows) {
    return frame_counts(start, end, env.stream, env.mr);
  }
  ColumnPtr keep;
  if (function.kind == WindowKind::kCountValid) {
    // COUNT(x) reads only x's validity (a geometry by its SQL NULL rows).
    auto const values =
        as_column(env, count_argument(env, function.arguments[0], sorted), sorted.rows, keep);
    return valid_counts(env, values, start, end);
  }
  auto const values =
      as_column(env, evaluate(env, function.arguments[0], sorted), sorted.rows, keep);
  auto const counts = valid_counts(env, values, start, end);
  auto const type = values.type().id();
  auto const exact = type == ::cudf::type_id::INT32 || type == ::cudf::type_id::INT64 ||
                     type == ::cudf::type_id::DECIMAL64;
  if (exact && (function.kind == WindowKind::kSum || function.kind == WindowKind::kAverage)) {
    auto sums = exact_sums(env, values, start, end);
    if (function.kind == WindowKind::kAverage) {
      return exact_averages(sums->view(), ::cudf::column_view{}, counts->view(), env.stream, env.mr);
    }
    if (type == ::cudf::type_id::INT32) {  // SUM(int4) is an int8
      sums = ::cudf::cast(sums->view(), ::cudf::data_type{::cudf::type_id::INT64}, env.stream, env.mr);
    }
    return null_where_empty(env, std::move(sums), counts->view());
  }
  auto const sum = function.kind == WindowKind::kSum || function.kind == WindowKind::kAverage;
  auto const average = function.kind == WindowKind::kAverage;
  // NUMERIC values are text; a Decimal wider than 18 digits is DECIMAL128.
  auto const numeric =
      type == ::cudf::type_id::STRING && function.result.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
  if (sum && numeric) {
    return numeric_frame_sums(env, values, average, counts->view(), start, end);
  }
  if (sum && type == ::cudf::type_id::DECIMAL128) {
    return wide_frame_sums(env, values, average, counts->view(), start, end);
  }
  if (numeric) {
    return numeric_frame_extremes(env, function, rows, values, counts->view(), start, end);
  }
  if (sum) {
    if (type != ::cudf::type_id::FLOAT64) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window SUM/AVG argument type");
    }
    ::cudf::numeric_scalar<double> zero(0.0, true, env.stream, env.mr);
    auto const filled = ::cudf::replace_nulls(values, zero, env.stream, env.mr);
    auto sums = frame_reduce(env, function, rows, filled->view(), start, end);
    // PostgreSQL raises when a sum of finite values overflows (float8pl).
    auto const flags = infinite_flags(values, env.stream, env.mr);
    auto const infinite_prefix = inclusive_sum(env, flags->view());
    auto const infinite =
        frame_differences(infinite_prefix->view(), start, end, env.stream, env.mr);
    if (sum_overflowed(sums->view(), counts->view(), infinite->view(), env.stream)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, "value out of range: overflow");
    }
    if (function.kind == WindowKind::kAverage) {
      auto const divisor =
          ::cudf::cast(counts->view(), ::cudf::data_type{::cudf::type_id::FLOAT64}, env.stream, env.mr);
      sums = ::cudf::binary_operation(sums->view(), divisor->view(), ::cudf::binary_operator::DIV,
                                    ::cudf::data_type{::cudf::type_id::FLOAT64}, env.stream, env.mr);
    }
    return null_where_empty(env, std::move(sums), counts->view());
  }
  // MIN/MAX: Float64 by PostgreSQL's total order (NaN above every number),
  // Boolean as 0/1 (MIN is bool_and, MAX bool_or).
  if (type == ::cudf::type_id::FLOAT64) {
    auto const keys = float64_keys(env, values);
    auto const reduced = frame_reduce(env, function, rows, keys->view(), start, end);
    auto extremes = float64_from_keys(env, reduced->view());
    // -0 and 0 are equal keys: the frame's last zero decides the sign.
    auto const zeros = zero_positions(values, env.stream, env.mr);
    auto const last_zero =
        ::cudf::scan(zeros->view(), *::cudf::make_max_aggregation<::cudf::scan_aggregation>(),
                   ::cudf::scan_type::INCLUSIVE, ::cudf::null_policy::EXCLUDE, env.stream, env.mr);
    sign_zero_extremes(extremes->mutable_view(), values, last_zero->view(), start, end,
                       env.stream);
    return null_where_empty(env, std::move(extremes), counts->view());
  }
  if (type == ::cudf::type_id::BOOL8) {
    auto const bits =
        ::cudf::cast(values, ::cudf::data_type{::cudf::type_id::INT8}, env.stream, env.mr);
    auto const reduced = frame_reduce(env, function, rows, bits->view(), start, end);
    auto result = ::cudf::cast(reduced->view(), ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                             env.mr);
    return null_where_empty(env, std::move(result), counts->view());
  }
  return null_where_empty(env, frame_reduce(env, function, rows, values, start, end),
                          counts->view());
}

}
