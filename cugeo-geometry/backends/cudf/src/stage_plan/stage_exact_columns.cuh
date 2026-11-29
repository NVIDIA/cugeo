// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "stage_plan/stage_exact_number.cuh"
#include "stage_plan/stage_exact_wide.cuh"

#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <type_traits>

namespace cugeo::geometry::cudf::detail::stage::exact {

// A Decimal32/64/128 or STRING column as an Operand.
inline Operand operand(::cudf::column_view column, ::cuda::stream_ref stream) {
  Operand out{};
  out.mask = column.null_mask();
  out.first = column.offset();
  switch (column.type().id()) {
    case ::cudf::type_id::DECIMAL32: out.kind = Operand::Kind::kDecimal32; break;
    case ::cudf::type_id::DECIMAL64: out.kind = Operand::Kind::kDecimal64; break;
    case ::cudf::type_id::DECIMAL128: out.kind = Operand::Kind::kDecimal128; break;
    case ::cudf::type_id::STRING: {
      out.kind = Operand::Kind::kText32;
      // An empty strings column may have no offsets child; no row is read.
      if (column.size() == 0) return out;
      ::cudf::strings_column_view const strings{column};
      auto const offsets = strings.offsets();
      if (offsets.type().id() == ::cudf::type_id::INT32) {
        out.kind = Operand::Kind::kText32;
      } else if (offsets.type().id() == ::cudf::type_id::INT64) {
        out.kind = Operand::Kind::kText64;
      } else {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Numeric text offsets");
      }
      // The kernels index these from the child's first element by
      // Operand::first, the parent's offset.
      out.values = cugeo::geometry::cudf_interop::offsets_origin(offsets);
      out.chars = strings.chars_begin(stream);
      return out;
    }
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact numeric operand type");
  }
  out.scale = -column.type().scale();
  out.values = column.head<void>();
  return out;
}

inline constexpr unsigned long long kNoError = ~0ull;

// CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED's message for a numeric value whose coefficient
// needs more than the 154 digits of the wide tier; PostgreSQL's numeric holds
// it.
inline constexpr char const* kNumericDigitsMessage = "numeric value needs more than 154 digits";

// The packed first error: (row << 3) | Status of the smallest raising row,
// where any row whose error PostgreSQL raises precedes every kOverflow row
// (a value past the tier, which PostgreSQL holds), so a pass that meets
// both reports PostgreSQL's error. In row-error mode (`row_errors`, one byte
// per row of the frame, Env::row_errors) a row PostgreSQL raises for is
// marked there instead, and the caller yields NULL for it.
__device__ inline void raise(unsigned long long* first, ::cudf::size_type row, Status status,
                             std::uint8_t* row_errors = nullptr) {
  if (row_errors != nullptr &&
      (status == Status::kDivisionByZero || status == Status::kOutOfRange)) {
    row_errors[row] = 1;
    return;
  }
  constexpr unsigned long long kPastTier = 1ull << 62;
  atomicMin(first, (status == Status::kOverflow ? kPastTier : 0ull) |
                       (static_cast<unsigned long long>(row) << 3) |
                       static_cast<unsigned long long>(status));
}

// Throws the error a packed first error (read back) names, if any.
// `out_of_range` is the message of Status::kOutOfRange ("integer out of
// range" / "bigint out of range"), for the kernels that report it.
inline void raise_packed(unsigned long long packed, char const* out_of_range = nullptr) {
  if (packed == kNoError) return;
  switch (static_cast<Status>(packed & 7u)) {
    case Status::kDivisionByZero:
      throw StatusError(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, "division by zero");
    case Status::kOutOfRange:
      if (out_of_range == nullptr) break;
      throw StatusError(CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE, out_of_range);
    case Status::kOverflow:
      throw StatusError(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, kNumericDigitsMessage);
    case Status::kMalformed:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage Numeric text is not a numeric literal");
    case Status::kOk:
      break;
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact arithmetic error status");
}

// Throws the error of the first raising row, if any (one device read).
inline void raise_first(rmm::device_scalar<unsigned long long> const& first,
                        ::cuda::stream_ref stream, char const* out_of_range = nullptr) {
  raise_packed(first.value(stream), out_of_range);
}

// Reads a pass's first error. For a 38-digit pass (Number) whose first error
// is a row past the tier (so no row raises a PostgreSQL error), returns
// false: the caller runs the pass again with WideNumber, which computes every
// value the 38-digit tier holds identically, so the result and the first
// error are the wide pass's. Otherwise throws the first error, if any, and
// returns true.
template <typename Value>
bool settle(rmm::device_scalar<unsigned long long> const& first, ::cuda::stream_ref stream,
            char const* out_of_range = nullptr) {
  auto const packed = first.value(stream);
  if (std::is_same_v<Value, Number> && packed != kNoError &&
      static_cast<Status>(packed & 7u) == Status::kOverflow) {
    return false;
  }
  raise_packed(packed, out_of_range);
  return true;
}

// `make(Number{})`, or when that returns nullptr (settle() found a 38-digit
// overflow), `make(WideNumber{})`.
template <typename Make>
auto tiered(Make const& make) {
  if (auto narrow = make(Number{})) return narrow;
  return make(WideNumber{});
}

// A STRING column whose row r prints values[r] (write_text). `offsets`
// holds rows + 1 entries, the first `rows` each row's text_size, or 0 for a
// row without text (an empty string the caller masks NULL); the column is
// built from it (text_column). No null mask.
template <typename Value>
[[nodiscard]] std::unique_ptr<::cudf::column> numeric_text(
    Value const* values, rmm::device_uvector<std::int64_t> offsets, ::cudf::size_type rows,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

}
