// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_window.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_exact_sums.hpp"
#include "stage_plan/stage_numeric_keys.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>

#include <cuda_runtime_api.h>

#include <vector>

namespace cugeo::geometry::cudf::detail::stage::window {
namespace {

std::unique_ptr<::cudf::column> inclusive_sum(Env& env, ::cudf::column_view values) {
  return ::cudf::scan(values, *::cudf::make_sum_aggregation<::cudf::scan_aggregation>(),
                    ::cudf::scan_type::INCLUSIVE, ::cudf::null_policy::EXCLUDE, env.stream, env.mr);
}

// Each frame's exact sum of a column without NULLs whose prefix sums cannot
// overflow (parts below 10^19, counts).
std::unique_ptr<::cudf::column> frame_sums(Env& env, ::cudf::column_view values,
                                         ::cudf::column_view start, ::cudf::column_view end) {
  auto const prefix = inclusive_sum(env, values);
  return frame_differences(prefix->view(), start, end, env.stream, env.mr);
}

std::unique_ptr<::cudf::column> row_numbers(Env& env, ::cudf::size_type rows) {
  ::cudf::numeric_scalar<std::int32_t> zero(0, true, env.stream, env.mr);
  return ::cudf::sequence(rows, zero, env.stream, env.mr);
}

// The distinct non-NULL INT32 values of `bins`, on the host.
std::vector<std::int32_t> distinct_bins(Env& env, ::cudf::column_view bins) {
  auto const unique = ::cudf::distinct(::cudf::table_view{{bins}}, {0},
                                     ::cudf::duplicate_keep_option::KEEP_ANY,
                                     ::cudf::null_equality::EQUAL, ::cudf::nan_equality::ALL_EQUAL,
                                     env.stream, env.mr);
  auto const present = ::cudf::drop_nulls(unique->view(), {0}, env.stream, env.mr);
  std::vector<std::int32_t> host(static_cast<std::size_t>(present->num_rows()));
  if (!host.empty()) {
    require_cuda(cudaMemcpyAsync(host.data(), present->get_column(0).view().data<std::int32_t>(),
                                 host.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                 env.stream.get()),
                 "window NUMERIC bins");
    require_cuda(cudaStreamSynchronize(env.stream.get()), "window NUMERIC bins");
  }
  return host;
}

}

std::unique_ptr<::cudf::column> wide_frame_sums(Env& env, ::cudf::column_view values, bool average,
                                              ::cudf::column_view counts, ::cudf::column_view start,
                                              ::cudf::column_view end) {
  auto const [low, high] = split_coefficients(values, env.stream, env.mr);
  auto const low_sums = frame_sums(env, low->view(), start, end);
  auto const high_sums = frame_sums(env, high->view(), start, end);
  if (average) {
    return exact_averages(low_sums->view(), high_sums->view(), counts, env.stream, env.mr);
  }
  return null_where_empty(env, wide_sums(low_sums->view(), high_sums->view(), env.stream, env.mr),
                          counts);
}

std::unique_ptr<::cudf::column> numeric_frame_sums(Env& env, ::cudf::column_view text, bool average,
                                                 ::cudf::column_view counts,
                                                 ::cudf::column_view start, ::cudf::column_view end) {
  auto const rows = text.size();
  auto const side = numeric_sum_rows(text, env.stream, env.mr);
  auto const labels = row_numbers(env, rows);
  ::cudf::numeric_scalar<std::int64_t> none(0, true, env.stream, env.mr);
  std::vector<std::unique_ptr<::cudf::table>> entries;
  for (auto const bin : distinct_bins(env, side->get_column(0).view())) {
    auto const parts = bin_parts(side->view(), rows, bin, env.stream, env.mr);
    auto low = frame_sums(env, parts.low->view(), start, end);
    auto high = frame_sums(env, parts.high->view(), start, end);
    auto const held = frame_sums(env, parts.present->view(), start, end);
    auto const keep = ::cudf::binary_operation(held->view(), none, ::cudf::binary_operator::GREATER,
                                             ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                             env.mr);
    ::cudf::numeric_scalar<std::int32_t> value(bin, true, env.stream, env.mr);
    auto const bins = ::cudf::make_column_from_scalar(value, rows, env.stream, env.mr);
    entries.push_back(cudf_compat::apply_retention_mask(
        ::cudf::table_view{{labels->view(), bins->view(), low->view(), high->view()}},
        keep->view(), env.stream, env.mr));
  }
  std::unique_ptr<::cudf::table> merged;
  if (entries.empty()) {
    // Every value is NULL: no side rows.
    std::vector<std::unique_ptr<::cudf::column>> empty;
    empty.push_back(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32}));
    empty.push_back(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::INT32}));
    empty.push_back(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::DECIMAL128, 0}));
    empty.push_back(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::DECIMAL128, 0}));
    merged = std::make_unique<::cudf::table>(std::move(empty));
  } else if (entries.size() == 1) {
    merged = std::move(entries.front());
  } else {
    std::vector<::cudf::table_view> views;
    for (auto const& entry : entries) views.push_back(entry->view());
    merged = ::cudf::concatenate(views, env.stream, env.mr);
  }
  auto const view = merged->view();
  return numeric_side_sums(view.column(0), view.select({1, 2, 3}), counts, average, env.stream,
                           env.mr);
}

std::unique_ptr<::cudf::column> numeric_frame_extremes(Env& env, WindowSpec const& function,
                                                     WindowRows const& rows,
                                                     ::cudf::column_view text,
                                                     ::cudf::column_view counts,
                                                     ::cudf::column_view start,
                                                     ::cudf::column_view end) {
  auto const count = text.size();
  auto const keys = numeric_order_keys(text, env.stream, env.mr);
  auto const numbers = row_numbers(env, count);
  // Sorted by value, then by row: ascending for MAX (the largest position is
  // the last of the largest values), descending for MIN (the smallest
  // position is the last of the smallest values).
  std::vector<::cudf::column_view> sort_keys;
  std::vector<::cudf::order> orders;
  for (auto const& key : keys) {
    sort_keys.push_back(key->view());
    orders.push_back(::cudf::order::ASCENDING);
  }
  sort_keys.push_back(numbers->view());
  orders.push_back(function.kind == WindowKind::kMax ? ::cudf::order::ASCENDING
                                                     : ::cudf::order::DESCENDING);
  std::vector<::cudf::null_order> const nulls(sort_keys.size(), ::cudf::null_order::AFTER);
  auto const order =
      cudf_compat::sorted_order(::cudf::table_view{sort_keys}, orders, nulls, env.stream,
                                 env.mr, env.mr);
  auto positions = std::move(::cudf::scatter(::cudf::table_view{{numbers->view()}}, order->view(),
                                           ::cudf::table_view{{numbers->view()}}, env.stream,
                                           env.mr)
                                 ->release()
                                 .front());
  if (text.nullable() && text.null_count() > 0) {
    positions->set_null_mask(::cudf::copy_bitmask(text, env.stream, env.mr), text.null_count());
  }
  auto const extreme = frame_reduce(env, function, rows, positions->view(), start, end);
  // A frame without a value has a NULL position: read past the rows.
  ::cudf::numeric_scalar<std::int32_t> past(count, true, env.stream, env.mr);
  auto const at = ::cudf::replace_nulls(extreme->view(), past, env.stream, env.mr);
  auto row = std::move(::cudf::gather(::cudf::table_view{{order->view()}}, at->view(),
                                    ::cudf::out_of_bounds_policy::NULLIFY, env.stream, env.mr)
                           ->release()
                           .front());
  auto const read = ::cudf::replace_nulls(row->view(), past, env.stream, env.mr);
  auto value = std::move(::cudf::gather(::cudf::table_view{{text}}, read->view(),
                                      ::cudf::out_of_bounds_policy::NULLIFY, env.stream, env.mr)
                             ->release()
                             .front());
  return null_where_empty(env, std::move(value), counts);
}

}
