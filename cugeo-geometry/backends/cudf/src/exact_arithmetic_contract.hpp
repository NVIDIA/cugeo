// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The exact arithmetic overloads of the program contract: PostgreSQL int4/int8
// and numeric `+ - * / %` and the int4/int8 to Decimal cast, mirroring
// crates/plan/src/arithmetic.rs.


#include "cugeo/geometry/cudf/api.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>

namespace cugeo::geometry::cudf::detail {

enum class ExactOp : std::uint8_t { kAdd, kSubtract, kMultiply, kDivide, kModulo };

struct ExactType final {
  std::uint32_t logical{};
  std::int32_t precision{};
  std::int32_t scale{};
  friend bool operator==(ExactType const&, ExactType const&) = default;
};

struct ExactOverload final {
  std::string_view detail;
  ExactType result;
};

inline constexpr std::int32_t kExactMaxPrecision = 38;

inline std::optional<ExactOp> exact_op(std::string_view name) noexcept {
  if (name == "core:add") return ExactOp::kAdd;
  if (name == "core:subtract") return ExactOp::kSubtract;
  if (name == "core:multiply") return ExactOp::kMultiply;
  if (name == "core:divide") return ExactOp::kDivide;
  if (name == "core:modulo") return ExactOp::kModulo;
  return std::nullopt;
}

inline bool exact_overload_detail(std::string_view detail) noexcept {
  return detail == "int32_int32" || detail == "int64_int64" || detail == "decimal_decimal" ||
         detail == "numeric_numeric";
}

// A Decimal whose precision and scale are within the 38-digit profile.
inline bool exact_decimal_valid(ExactType const& type) noexcept {
  return type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && type.precision >= 1 &&
         type.precision <= kExactMaxPrecision && type.scale >= 0 &&
         type.scale <= type.precision;
}

inline std::optional<ExactOverload> exact_overload(ExactOp op, ExactType const& left,
                                                   ExactType const& right) noexcept {
  if (left.logical == right.logical &&
      (left.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 || left.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64)) {
    return ExactOverload{left.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ? "int32_int32" : "int64_int64",
                         ExactType{left.logical, 0, 0}};
  }
  auto const numeric = [](ExactType const& type) {
    return exact_decimal_valid(type) || type.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
  };
  if (!numeric(left) || !numeric(right)) return std::nullopt;
  ExactOverload const text{"numeric_numeric", ExactType{CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC, 0, 0}};
  if (left.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC || right.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) return text;
  auto const p1 = left.precision, s1 = left.scale, p2 = right.precision, s2 = right.scale;
  auto const scale = std::max(s1, s2);
  auto const decimal = [&](std::int32_t precision, std::int32_t s) {
    if (precision > kExactMaxPrecision) return text;
    return ExactOverload{"decimal_decimal", ExactType{CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, precision, s}};
  };
  switch (op) {
    case ExactOp::kAdd:
    case ExactOp::kSubtract:
      return decimal(std::max(p1 - s1, p2 - s2) + scale + 1, scale);
    case ExactOp::kMultiply:
      return decimal(p1 + p2, s1 + s2);
    case ExactOp::kModulo:
      return decimal(std::min(p1 - s1, p2 - s2) + scale, scale);
    case ExactOp::kDivide:
      return text;
  }
  return std::nullopt;
}

// PostgreSQL's int4/int8 to numeric cast as Decimal(10,0) / Decimal(19,0).
inline std::optional<ExactType> exact_integer_decimal(std::uint32_t logical) noexcept {
  if (logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32) return ExactType{CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 10, 0};
  if (logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64) return ExactType{CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 19, 0};
  return std::nullopt;
}

}
