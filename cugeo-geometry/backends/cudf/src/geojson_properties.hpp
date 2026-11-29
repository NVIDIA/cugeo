// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device helpers of the GeoJSON source (geojson_source.cpp): the JSON lines
// the libcudf JSON reader parses, and the JSON token kinds of a column read
// as raw strings, from which each property column's type is decided.

#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::geojson {

// One line per Feature, `{"i":<id>,"p":<properties>}` and LF, from the
// framed {begin, end} spans into chars: an empty id span is null, an empty or
// null properties span is {}. CR and LF bytes of the copied values (JSON
// whitespace there; the framer rejects them inside strings) become spaces.
[[nodiscard]] rmm::device_buffer build_lines(std::uint8_t const* chars,
                                             std::uint64_t const* id_spans,
                                             std::uint64_t const* property_spans,
                                             std::uint64_t features,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref resource);

// JSON token kinds of a STRING column holding raw value tokens (the reader's
// forced-string dtype with quotes kept), one bit each over the valid rows.
enum TokenKind : std::uint32_t {
  kString = 1u << 0,
  kInteger = 1u << 1,      // -?digits, within int64
  kFraction = 1u << 2,     // a number with a fraction or exponent
  kBoolean = 1u << 3,
  kNested = 1u << 4,       // an object or array
  kBigInteger = 1u << 5,   // an integer beyond int64
  kOther = 1u << 6
};
[[nodiscard]] std::uint32_t token_kinds(::cudf::column_view const& strings,
                                        ::cuda::stream_ref stream);

}
