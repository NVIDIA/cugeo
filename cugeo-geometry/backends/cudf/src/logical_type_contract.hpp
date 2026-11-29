// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sha256.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cstring>
#include <optional>
#include <string>

namespace cugeo::geometry::cudf::detail {

constexpr bool spatial_logical_type(std::uint32_t logical_type) noexcept {
  return logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY || logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY;
}

constexpr std::uint32_t geometry_axes_mask(std::uint32_t axes) noexcept {
  return axes == CUGEO_GEOMETRY_CUDF_AXES_ANY ? 15u
       : axes >= CUGEO_GEOMETRY_CUDF_AXES_XY && axes <= CUGEO_GEOMETRY_CUDF_AXES_XYZM ? 1u << (axes - 1) : 0u;
}

// Text, numeric text and binary columns are stored as offsets plus a byte
// buffer (a libcudf STRING column; Int32 or Int64 offsets on input, as
// cugeo_geometry_cudf_column_desc.text_offset_width declares, with at most INT32_MAX bytes
// under Int32 offsets; Int64 in a result); every other ordinary type is
// fixed width. Only text and numeric
// text promise UTF-8 bytes.
constexpr bool offsets_layout_type(std::uint32_t logical_type) noexcept {
  return logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT ||
         logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC ||
         logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
}

// The bytes of one stored value of a Decimal of `precision` (api.h): 8
// (DECIMAL64) up to CUGEO_GEOMETRY_CUDF_DECIMAL64_MAX_PRECISION, 16 (DECIMAL128) up to
// CUGEO_GEOMETRY_CUDF_DECIMAL_MAX_PRECISION, and 0 for a precision outside 1 to
// CUGEO_GEOMETRY_CUDF_DECIMAL_MAX_PRECISION.
constexpr std::uint64_t decimal_value_bytes(std::int32_t precision) noexcept {
  if (precision < 1) return 0;
  if (precision <= static_cast<std::int32_t>(CUGEO_GEOMETRY_CUDF_DECIMAL64_MAX_PRECISION)) return 8;
  if (precision <= static_cast<std::int32_t>(CUGEO_GEOMETRY_CUDF_DECIMAL_MAX_PRECISION)) return 16;
  return 0;
}

// The bytes of one stored value of a fixed-width column of `logical_type`
// (Date as Int32 days, Timestamp and Duration as Int64 ticks, a Decimal of
// `decimal_precision` by decimal_value_bytes); 0 for any other type and for
// a Decimal precision decimal_value_bytes rejects.
constexpr std::uint64_t fixed_value_bytes(std::uint32_t logical_type,
                                          std::int32_t decimal_precision) noexcept {
  switch (logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return 1;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return 4;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION: return 8;
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL: return decimal_value_bytes(decimal_precision);
    default: return 0;
  }
}

// The declared layout of an ordinary column of `logical_type` (api.h).
constexpr std::uint32_t ordinary_layout(std::uint32_t logical_type) noexcept {
  return logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY ? CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL
         : offsets_layout_type(logical_type) ? CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT
                                             : CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
}

// A result column of `logical_type` in `layout` publishes Int64 offsets plus
// bytes: the ordinary offsets types, and Geometry encoded one geometry per
// row (every layout but GEOMETRY_GEOARROW).
constexpr bool result_offsets_type(std::uint32_t logical_type, std::uint32_t layout) noexcept {
  return offsets_layout_type(logical_type) ||
         (spatial_logical_type(logical_type) && layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW);
}
constexpr bool result_layout_admitted(std::uint32_t logical_type,
                                      std::uint32_t layout) noexcept {
  return spatial_logical_type(logical_type)
             ? layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR || layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB ||
                   layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
             : layout == ordinary_layout(logical_type);
}

// Whether `geometry_type` is an ISO WKB type code a GEOMETRY_GEOARROW column
// may declare: family 1..6 plus 0, 1000, 2000 or 3000.
[[nodiscard]] constexpr bool geoarrow_type_valid(std::uint32_t geometry_type) noexcept
{
  return geometry_type % 1000 >= 1 && geometry_type % 1000 <= 6 && geometry_type / 1000 <= 3;
}

// Whether a GEOMETRY_GEOARROW_OR_WKB field may declare `geometry_type`: a
// MultiLineString or MultiPolygon, the types whose GeoArrow publication
// promotes a row of another family.
[[nodiscard]] constexpr bool geoarrow_or_wkb_type_valid(std::uint32_t geometry_type) noexcept
{
  return geoarrow_type_valid(geometry_type) &&
         (geometry_type % 1000 == 5 || geometry_type % 1000 == 6);
}

// Whether the layouts that publish no per-row SRID (GEOMETRY_WKB,
// GEOMETRY_GEOARROW, GEOMETRY_GEOARROW_OR_WKB) hold `layout`: the layouts
// whose field carries its SRID.
[[nodiscard]] constexpr bool srid_free_layout(std::uint32_t layout) noexcept
{
  return layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB || layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW ||
         layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB;
}

[[nodiscard]] constexpr bool layout_srid_valid(std::uint32_t layout, std::int32_t srid,
                                               std::uint32_t source) noexcept
{
  if (source == CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS) return srid == 0 && srid_free_layout(layout);
  return source == CUGEO_GEOMETRY_CUDF_SRID_DECLARED &&
         (srid == 0 || (srid > 0 && (srid_free_layout(layout) || layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR)));
}

// Whether a program's result field of `logical_type` may declare `layout`:
// a layout a result column publishes, or GEOMETRY_GEOARROW_OR_WKB.
[[nodiscard]] constexpr bool result_field_layout_admitted(std::uint32_t logical_type,
                                                          std::uint32_t layout) noexcept
{
  return result_layout_admitted(logical_type, layout) ||
         (spatial_logical_type(logical_type) && layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB);
}

// Whether a result column of a field declared `declared` may publish
// `published`: the field's own layout, or GEOMETRY_GEOARROW or GEOMETRY_WKB
// for a GEOMETRY_GEOARROW_OR_WKB field.
[[nodiscard]] constexpr bool published_layout_admitted(std::uint32_t declared,
                                                       std::uint32_t published) noexcept
{
  return declared == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB
             ? published == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW ||
                   published == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB
             : published == declared;
}

// The list levels of a GeoArrow family: 0 for Point, 1 for LineString and
// MultiPoint, 2 for Polygon and MultiLineString, 3 for MultiPolygon.
[[nodiscard]] constexpr std::uint32_t geoarrow_levels(std::uint32_t geometry_type) noexcept
{
  constexpr std::uint32_t levels[7] = {0, 0, 1, 2, 1, 2, 3};
  return levels[geometry_type % 1000 % 7];
}

// The ordinates per coordinate of a declared type: 2 (XY), 3 (XYZ, XYM) or 4.
[[nodiscard]] constexpr std::uint32_t geoarrow_ordinates(std::uint32_t geometry_type) noexcept
{
  auto const dimension = geometry_type / 1000;
  return dimension == 0 ? 2 : dimension == 3 ? 4 : 3;
}

// Returns the canonical Rust ValueType v1 digest when the fixed C ABI tuple
// contains the complete logical type identity. Geometry, Geography, and
// Opaque carry additional identity only in type_digest and therefore have no
// reconstruction from this tuple.
inline std::optional<cugeo_geometry_cudf_digest256> canonical_value_type_digest(
    std::uint32_t logical_type, std::int32_t decimal_precision,
    std::int32_t decimal_scale, std::uint32_t time_unit,
    std::uint32_t timestamp_adjusted_to_utc, std::uint32_t nullable) {
  bool const no_decimal = decimal_precision == 0 && decimal_scale == 0;
  bool const no_time = time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE &&
                       timestamp_adjusted_to_utc ==
                           CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
  if (nullable > 1) return std::nullopt;

  std::string data;
  switch (logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
      if (!no_decimal || !no_time) return std::nullopt;
      data = R"({"kind":"Boolean"})";
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
      if (!no_decimal || !no_time) return std::nullopt;
      data = R"({"kind":"Int32"})";
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
      if (!no_decimal || !no_time) return std::nullopt;
      data = R"({"kind":"Int64"})";
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
      if (!no_decimal || !no_time) return std::nullopt;
      data = R"({"kind":"Float64"})";
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
      if (!no_decimal || !no_time) return std::nullopt;
      data = R"({"kind":"Text","detail":{"encoding":"utf8","comparison":"binary"}})";
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
      if (!no_decimal || !no_time) return std::nullopt;
      data = R"({"kind":"Binary"})";
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      if (decimal_precision < 1 || decimal_precision > 38 ||
          decimal_scale < 0 || decimal_scale > decimal_precision || !no_time) {
        return std::nullopt;
      }
      data = R"({"kind":"Decimal","detail":{"precision":)" +
             std::to_string(decimal_precision) + R"(,"scale":)" +
             std::to_string(decimal_scale) + "}}";
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
      if (!no_decimal || !no_time) return std::nullopt;
      data = R"({"kind":"Numeric"})";
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      if (!no_decimal ||
          timestamp_adjusted_to_utc != CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE) {
        return std::nullopt;
      }
      if (time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) {
        data = R"({"kind":"Timestamp","detail":{"unit":"millisecond"}})";
      } else if (time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) {
        data = R"({"kind":"Timestamp","detail":{"unit":"microsecond"}})";
      } else {
        return std::nullopt;
      }
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      if (!no_decimal || timestamp_adjusted_to_utc !=
                             CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE) {
        return std::nullopt;
      }
      if (time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) {
        data = R"({"kind":"Duration","detail":{"unit":"millisecond"}})";
      } else if (time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) {
        data = R"({"kind":"Duration","detail":{"unit":"microsecond"}})";
      } else {
        return std::nullopt;
      }
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
      if (!no_decimal || !no_time) return std::nullopt;
      data = R"({"kind":"Date"})";
      break;
    default: return std::nullopt;
  }

  auto const preimage =
      std::string{R"({"domain":"spatial-execution/value-type","value":{"data":)"} +
      data + R"(,"nullable":)" + (nullable != 0 ? "true" : "false") + "}}";
  auto const digest = Sha256::hash(preimage);
  cugeo_geometry_cudf_digest256 result{};
  std::memcpy(result.bytes, digest.data(), digest.size());
  return result;
}

inline bool canonical_value_type_digest_equal(
    std::uint32_t logical_type, std::int32_t decimal_precision,
    std::int32_t decimal_scale, std::uint32_t time_unit,
    std::uint32_t timestamp_adjusted_to_utc, std::uint32_t nullable,
    cugeo_geometry_cudf_digest256 const& expected) {
  auto const actual = canonical_value_type_digest(
      logical_type, decimal_precision, decimal_scale, time_unit,
      timestamp_adjusted_to_utc, nullable);
  return actual.has_value() &&
         std::memcmp(actual->bytes, expected.bytes, sizeof(expected.bytes)) == 0;
}

}
