// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// All input must arrive before a WINDOW breaker emits results.

#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_window_kernels.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

// The WINDOW relation over `input`, all of its input rows.
[[nodiscard]] Frame apply_window(Env& env, Relation const& relation, Frame const& input);

namespace window {

// COUNT, SUM, AVG, MIN or MAX `function` over each sorted row's frame
// [start, end) of `sorted` (the rows apply_window sorted), typed as the
// function's result.
[[nodiscard]] std::unique_ptr<::cudf::column> frame_aggregate(Env& env, WindowSpec const& function,
                                                            Frame const& sorted,
                                                            WindowRows const& rows,
                                                            ::cudf::column_view start,
                                                            ::cudf::column_view end);

// SUM (of `values` without NULLs), MIN or MAX of `values` over each frame
// (NULL for a frame without values only for MIN/MAX; the caller masks).
[[nodiscard]] std::unique_ptr<::cudf::column> frame_reduce(Env& env, WindowSpec const& function,
                                                         WindowRows const& rows,
                                                         ::cudf::column_view values,
                                                         ::cudf::column_view start,
                                                         ::cudf::column_view end);

// `column` with NULL where the INT64 `counts` is 0 (and where it already is
// NULL).
[[nodiscard]] std::unique_ptr<::cudf::column> null_where_empty(Env& env,
                                                             std::unique_ptr<::cudf::column> column,
                                                             ::cudf::column_view counts);

// stage_window_exact.cpp. `counts` holds each frame's non-NULL values.
// SUM (or, with `average`, AVG) over a Decimal wider than 18 digits, as
// NUMERIC text.
[[nodiscard]] std::unique_ptr<::cudf::column> wide_frame_sums(Env& env, ::cudf::column_view values,
                                                            bool average, ::cudf::column_view counts,
                                                            ::cudf::column_view start,
                                                            ::cudf::column_view end);
// SUM (or, with `average`, AVG) over NUMERIC text, as NUMERIC text.
[[nodiscard]] std::unique_ptr<::cudf::column> numeric_frame_sums(Env& env, ::cudf::column_view text,
                                                               bool average,
                                                               ::cudf::column_view counts,
                                                               ::cudf::column_view start,
                                                               ::cudf::column_view end);
// MIN or MAX (`function`'s kind) over NUMERIC text: the frame's last of its
// equal extreme values.
[[nodiscard]] std::unique_ptr<::cudf::column> numeric_frame_extremes(
    Env& env, WindowSpec const& function, WindowRows const& rows, ::cudf::column_view text,
    ::cudf::column_view counts, ::cudf::column_view start, ::cudf::column_view end);

}

}
