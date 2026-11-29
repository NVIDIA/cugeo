// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns libcudf's offsets-width rule (text_offsets_width: INT64 from
// LIBCUDF_LARGE_STRINGS_THRESHOLD, at most 2^31 - 1, chars on, INT32 below),
// the offsets child built by that rule from Int64 offsets
// (text_offsets_column) and the STRING column (text_column), and
// the conversion of a strings column between the two widths
// (with_text_offsets_width).
// Producers that take the width from it: text_column for the stage's NUMERIC
// text and NUMERIC sort-key tails; text_offsets_column for DBF, FlatGeobuf and FileGDB
// text; text_offsets_width directly for the aggregate's host NUMERIC text and
// for Arrow import (Registration::text and assemble).
// Producers that do not: result WKB exports, fixed at INT64 by the result
// contract; the geometry type-name table, fixed at INT32; copied geometry
// keys, whose width cudf-interop's copy_wkb_export picks from the payload
// bound it is given; CSV text and Parquet, whose widths libcudf gives.
// Does not own any strings semantics.

#include <cudf/column/column.hpp>
#include <cudf/types.hpp>

#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail {

// libcudf's offsets width for a strings column of `chars` bytes: INT64 from
// ::cudf::strings::get_offset64_threshold() (at most 2^31 - 1) on, INT32 below.
[[nodiscard]] ::cudf::type_id text_offsets_width(std::int64_t chars);

// The offsets child of width text_offsets_width(chars) for the
// offsets.size() - 1 rows that the Int64 `offsets` (first 0, nondecreasing,
// last chars) address, and where the caller writes them: at INT64 the child
// is `offsets` itself, moved from, and `narrow` is null; at INT32 the child
// is new and uninitialized, `narrow` is its data, and the caller fills it
// from `offsets`, which it keeps until that pass on `stream` has read them.
// Allocates on `stream` from `mr`.
struct TextOffsetsColumn final {
  std::unique_ptr<::cudf::column> column;
  std::int32_t* narrow{};
};
[[nodiscard]] TextOffsetsColumn text_offsets_column(rmm::device_uvector<std::int64_t>& offsets,
                                                    std::int64_t chars, ::cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr);

// The STRING column of offsets.size() - 1 rows over `chars`, whose Int64
// `offsets` (first 0, nondecreasing, last chars.size()) it takes, with
// offsets of text_offsets_width(chars.size()): `offsets` itself at INT64, a
// narrowed copy enqueued on `stream` at INT32. No null mask.
[[nodiscard]] std::unique_ptr<::cudf::column> text_column(rmm::device_uvector<std::int64_t> offsets,
                                                        rmm::device_buffer chars,
                                                        ::cuda::stream_ref stream,
                                                        rmm::device_async_resource_ref mr);

// `column` (a STRING column with zero offset) with offsets of `width`
// (INT32 or INT64). A column already of that width, or without an offsets
// child, is returned as is. Narrowing a column of more than 2^31 - 1 chars
// throws CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED: Int32 offsets cannot address it.
[[nodiscard]] std::unique_ptr<::cudf::column> with_text_offsets_width(
    std::unique_ptr<::cudf::column> column, ::cudf::type_id width, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

}
