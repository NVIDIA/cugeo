// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sha256.hpp"
#include "logical_type_contract.hpp"
#include "semantic_identities.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// Must match cugeo-geometry-plan functions::postgis_srid for every int4 label.
[[nodiscard]] constexpr std::int32_t canonical_postgis_srid(std::int32_t srid) noexcept {
  return srid <= 0 ? 0 : srid > 999999 ? 999000 + srid % 999 : srid;
}

// One authenticated parse result serves both admission and materialization.
// Coordinates use the CugeoGeometryCuda XY stride (x, y, z=0, m=0), while
// ring_offsets are vertex offsets and include the terminal offset.
struct ParsedGeometryWktLiteral final {
  std::uint32_t family_mask{};
  std::uint32_t axes{CUGEO_GEOMETRY_CUDF_AXES_XY};
  // SRID 0 is the exact C-ABI spelling of the canonical absent-CRS contract.
  std::int32_t srid{};
  std::vector<double> coordinates;
  std::vector<std::uint64_t> ring_offsets;
};

inline constexpr std::string_view kPointWktLiteralDetail =
    "geometry_wkt_point_xy_srid_0";
inline constexpr std::string_view kPolygonWktLiteralDetail =
    "geometry_wkt_polygon_xy_srid_0";

namespace geometry_literal_detail {

struct MaterializeGeometryWkt final {};
inline constexpr MaterializeGeometryWkt materialize_geometry_wkt{};

class WktCursor final {
 public:
  explicit WktCursor(cugeo_geometry_cudf_bytes text) noexcept
      : first_(text.data), current_(text.data),
        last_(text.data == nullptr ? nullptr : text.data + text.size) {}

  template <bool materialize>
  [[nodiscard]] std::optional<ParsedGeometryWktLiteral> geometry()
      noexcept(!materialize) {
    if (first_ == nullptr || first_ == last_) return std::nullopt;
    whitespace();
    ParsedGeometryWktLiteral result;
    if (keyword("POINT")) {
      result.family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    } else if (keyword("POLYGON")) {
      result.family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
    } else {
      return std::nullopt;
    }
    whitespace();
    if (!byte('(')) return std::nullopt;
    if (result.family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT) {
      whitespace();
      if (!coordinate<materialize>(result.coordinates).has_value()) {
        return std::nullopt;
      }
      whitespace();
      if (!byte(')')) return std::nullopt;
      whitespace();
      return current_ == last_ ? std::optional<ParsedGeometryWktLiteral>{
                                    std::move(result)}
                              : std::nullopt;
    }
    if constexpr (materialize) result.ring_offsets.push_back(0);
    do {
      whitespace();
      if (!ring<materialize>(result)) return std::nullopt;
      whitespace();
    } while (consume(','));
    if (!byte(')')) return std::nullopt;
    whitespace();
    return current_ == last_ ? std::optional<ParsedGeometryWktLiteral>{
                                  std::move(result)}
                            : std::nullopt;
  }

 private:
  struct Coordinate final {
    double x{};
    double y{};
    bool operator==(Coordinate const&) const = default;
  };

  template <bool materialize>
  [[nodiscard]] bool ring(ParsedGeometryWktLiteral& result)
      noexcept(!materialize) {
    if (!byte('(')) return false;
    whitespace();
    auto first = coordinate<materialize>(result.coordinates);
    if (!first.has_value()) return false;
    auto last = *first;
    std::size_t count = 1;
    while (true) {
      whitespace();
      if (!consume(',')) break;
      whitespace();
      auto next = coordinate<materialize>(result.coordinates);
      if (!next.has_value() || count == static_cast<std::size_t>(-1)) {
        return false;
      }
      last = *next;
      ++count;
    }
    whitespace();
    if (!byte(')') || count < 4 || *first != last) return false;
    if constexpr (materialize) {
      result.ring_offsets.push_back(
          static_cast<std::uint64_t>(result.coordinates.size() / 4));
    }
    return true;
  }

  template <bool materialize>
  [[nodiscard]] std::optional<Coordinate> coordinate(
      std::vector<double>& values) noexcept(!materialize) {
    auto x = number();
    if (!x.has_value()) return std::nullopt;
    auto const separator = current_;
    whitespace();
    if (current_ == separator) return std::nullopt;
    auto y = number();
    if (!y.has_value()) return std::nullopt;
    if constexpr (materialize) {
      values.insert(values.end(), {*x, *y, 0.0, 0.0});
    }
    return Coordinate{*x, *y};
  }

  [[nodiscard]] std::optional<double> number() noexcept {
    auto const start = current_;
    if (peek('-')) ++current_;
    auto const integer = digits();
    auto const decimal = consume('.');
    auto const fraction = decimal ? digits() : 0;
    if (integer + fraction == 0) {
      current_ = start;
      return std::nullopt;
    }
    if (peek('e') || peek('E')) {
      if (decimal && fraction == 0) {
        current_ = start;
        return std::nullopt;
      }
      ++current_;
      if (peek('+') || peek('-')) ++current_;
      if (digits() == 0) {
        current_ = start;
        return std::nullopt;
      }
    }
    auto end = current_;
    if (decimal && fraction == 0) --end;
    double value{};
    auto converted = std::from_chars(
        reinterpret_cast<char const*>(start),
        reinterpret_cast<char const*>(end), value,
        std::chars_format::general);
    if (converted.ec != std::errc{} ||
        converted.ptr != reinterpret_cast<char const*>(end) ||
        !std::isfinite(value)) {
      current_ = start;
      return std::nullopt;
    }
    return value;
  }

  [[nodiscard]] std::size_t digits() noexcept {
    auto const start = current_;
    while (current_ != last_ && *current_ >= '0' && *current_ <= '9') {
      ++current_;
    }
    return static_cast<std::size_t>(current_ - start);
  }

  void whitespace() noexcept {
    while (current_ != last_ &&
           (*current_ == ' ' || *current_ == '\t' || *current_ == '\n' ||
            *current_ == '\r')) {
      ++current_;
    }
  }

  [[nodiscard]] bool keyword(std::string_view expected) noexcept {
    if (static_cast<std::size_t>(last_ - current_) < expected.size()) return false;
    for (std::size_t index = 0; index < expected.size(); ++index) {
      auto byte = current_[index];
      if (byte >= 'a' && byte <= 'z') byte = static_cast<std::uint8_t>(byte - 32);
      if (byte != static_cast<std::uint8_t>(expected[index])) return false;
    }
    current_ += expected.size();
    return true;
  }

  [[nodiscard]] bool peek(std::uint8_t expected) const noexcept {
    return current_ != last_ && *current_ == expected;
  }

  [[nodiscard]] bool byte(std::uint8_t expected) noexcept {
    return consume(expected);
  }

  [[nodiscard]] bool consume(std::uint8_t expected) noexcept {
    if (!peek(expected)) return false;
    ++current_;
    return true;
  }

  std::uint8_t const* first_{};
  std::uint8_t const* current_{};
  std::uint8_t const* last_{};
};

}

[[nodiscard]] inline std::optional<ParsedGeometryWktLiteral>
parse_geometry_wkt_literal(cugeo_geometry_cudf_bytes text) noexcept {
  return geometry_literal_detail::WktCursor{text}.geometry<false>();
}

[[nodiscard]] inline std::optional<ParsedGeometryWktLiteral>
parse_geometry_wkt_literal(
    cugeo_geometry_cudf_bytes text,
    geometry_literal_detail::MaterializeGeometryWkt) {
  return geometry_literal_detail::WktCursor{text}.geometry<true>();
}

[[nodiscard]] inline bool geometry_wkt_literal_detail_matches(
    cugeo_geometry_cudf_bytes detail, std::uint32_t family_mask) noexcept {
  auto const expected = family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT
                          ? kPointWktLiteralDetail
                          : family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
                              ? kPolygonWktLiteralDetail
                              : std::string_view{};
  return !expected.empty() && detail.size == expected.size() &&
         std::memcmp(detail.data, expected.data(), expected.size()) == 0;
}

// Exact Rust ValueType digest for canonical geometry facts.
// This proves family predicates without treating an opaque caller digest as
// sufficient authority.
[[nodiscard]] inline std::optional<cugeo_geometry_cudf_digest256>
canonical_geometry_type_digest(std::uint32_t family_mask,
                               std::uint32_t axes_mask, bool may_be_empty,
                               bool nullable, std::int32_t srid,
                               bool unknown_crs,
                               std::uint32_t logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
  constexpr std::array<std::pair<std::uint32_t, std::string_view>, 7> families{{
      {CUGEO_GEOMETRY_CUDF_FAMILY_POINT, "Point"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, "LineString"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, "Polygon"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, "MultiPoint"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING, "MultiLineString"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON, "MultiPolygon"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION, "GeometryCollection"},
  }};
  constexpr std::uint32_t known_families =
      CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON |
      CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING |
      CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION;
  if (!spatial_logical_type(logical_type) || family_mask == 0 || (family_mask & ~known_families) != 0 ||
      axes_mask == 0 || (axes_mask & ~CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_MASK) != 0 || srid < 0 ||
      (unknown_crs && srid != 0)) {
    return std::nullopt;
  }
  std::string preimage = R"({"domain":"spatial-execution/value-type","value":{"data":{"kind":")";
  preimage += logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY ? "Geography" : "Geometry";
  preimage += R"(","detail":{"families":[")";
  bool first = true;
  for (auto const& [bit, name] : families) {
    if ((family_mask & bit) == 0) continue;
    if (!first) preimage += R"(",")";
    preimage += name;
    first = false;
  }
  preimage += R"("],"axes":[")";
  first = true;
  constexpr std::array<std::string_view, 4> axes{"XY", "XYZ", "XYM", "XYZM"};
  for (std::uint32_t bit = 0; bit < axes.size(); ++bit) {
    if ((axes_mask & (1u << bit)) == 0) continue;
    if (!first) preimage += R"(",")";
    preimage += axes[bit];
    first = false;
  }
  preimage += R"("],"may_be_empty":)";
  preimage += may_be_empty ? "true" : "false";
  preimage += R"(,"properties":)";
  preimage += kCrsPropertyPrefix;
  if (srid > 0) {
    preimage += R"({"state":"Uniform","value":{"kind":"Crs","value":{"kind":"Opaque","producer":"postgis:srid","identity":")";
    preimage += std::to_string(srid);
    preimage += R"("}}})";
  } else {
    preimage += unknown_crs ? R"({"state":"Unknown"})" : R"({"state":"Absent"})";
  }
  preimage += kPlanarPropertySuffix;
  preimage += R"(}},"nullable":)";
  preimage += nullable ? "true}}" : "false}}";
  Sha256 hash;
  hash.update(preimage);
  return hash.finish();
}

[[nodiscard]] inline bool canonical_geometry_record_valid(
    cugeo_geometry_cudf_semantic_record const& record, cugeo_geometry_cudf_digest256 const& digest) {
  if (record.geometry_family_mask == 0)
    return record.geometry_srid == 0 && record.geometry_flags == 0;
  if ((record.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT && record.kind != CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT) ||
      !spatial_logical_type(record.arguments[1]) ||
      record.geometry_flags > ((std::uint64_t{CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_MASK} << CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT) | 3))
    return false;
  auto const expected = canonical_geometry_type_digest(
      record.geometry_family_mask, static_cast<std::uint32_t>(record.geometry_flags >> CUGEO_GEOMETRY_CUDF_GEOMETRY_AXES_SHIFT),
      (record.geometry_flags & 1) != 0,
      record.arguments[2] != 0, record.geometry_srid, (record.geometry_flags & 2) != 0, record.arguments[1]);
  return expected.has_value() &&
         std::memcmp(expected->bytes, digest.bytes, sizeof(digest.bytes)) == 0;
}

// Exact Rust ValueType digest for a non-null, nonempty planar XY literal
// with absent CRS. The family is deliberately singular.
[[nodiscard]] inline std::optional<cugeo_geometry_cudf_digest256>
geometry_wkt_literal_type_digest(std::uint32_t family_mask) {
  if (family_mask != CUGEO_GEOMETRY_CUDF_FAMILY_POINT && family_mask != CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON)
    return std::nullopt;
  return canonical_geometry_type_digest(family_mask, 1u, false, false, 0, false);
}

// Families CugeoGeometryCuda represents: its Point kind, and its Region kind
// (LineString, Polygon, MultiPoint, MultiLineString, MultiPolygon, and the
// Points of a column mixing them with those families). A native path narrows
// this further to the families its implementation executes (only the per-row
// geometry functions execute MultiPoint and MultiLineString rows).
inline constexpr std::uint32_t kCugeoGeometryCudaRegionFamilies =
    CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT |
    CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;

// An unknown CRS admits every SRID label `srid` >= 0: its values carry their
// own label (the records of a one-argument ST_GeomFromWKB decode).
struct InputGeometryType final {
  std::uint32_t family_mask{};
  bool nullable{};
  bool unknown_crs{};
};

[[nodiscard]] inline bool bounded_input_geometry_facts(std::uint32_t family_mask, std::uint32_t axes,
                                                       std::int32_t srid, std::uint32_t families) {
  return family_mask != 0 && (family_mask & ~families) == 0 &&
         geometry_axes_mask(axes) != 0 && srid >= 0 && srid <= 999999;
}

[[nodiscard]] inline std::optional<InputGeometryType>
supported_input_geometry_type(cugeo_geometry_cudf_digest256 const &type_digest, std::int32_t srid, std::uint32_t families,
                              std::uint32_t logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, std::uint32_t axes_mask = 1u) {
  for (std::uint32_t mask = 1; mask <= families; ++mask) {
    if ((mask & ~families) != 0) continue;
    for (bool nullable : {false, true}) {
      for (bool unknown : {false, true}) {
        if (unknown && srid < 0) continue;
        auto const expected = canonical_geometry_type_digest(
            mask, axes_mask, true, nullable, unknown ? 0 : srid, unknown, logical_type);
        if (expected.has_value() &&
            std::memcmp(expected->bytes, type_digest.bytes,
                        sizeof(type_digest.bytes)) == 0) {
          return InputGeometryType{mask, nullable, unknown};
        }
      }
    }
  }
  return std::nullopt;
}

}
