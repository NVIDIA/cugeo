// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geoarrow_schema.hpp"

#include "api_boundary.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::string_view kExtensionName{"ARROW:extension:name"};
// Matches the cugeo-geometry-cuda GeoArrow importer's metadata-entry cap.
constexpr std::size_t kMaximumMetadataEntries = 64;

[[noreturn]] void malformed_metadata()
{
  throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "Arrow field metadata");
}

[[noreturn]] void malformed_layout()
{
  throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "GeoArrow field layout");
}

std::uint32_t take_u32(std::span<char const> input, std::size_t& offset)
{
  if (offset > input.size() || input.size() - offset < 4) malformed_metadata();
  std::int32_t signed_value{};
  std::memcpy(&signed_value, input.data() + offset, sizeof(signed_value));
  offset += 4;
  if (signed_value < 0) malformed_metadata();
  return static_cast<std::uint32_t>(signed_value);
}

std::string_view take_text(std::span<char const> input, std::size_t& offset)
{
  auto const count = static_cast<std::size_t>(take_u32(input, offset));
  if (offset > input.size() || count > input.size() - offset) malformed_metadata();
  std::string_view result{input.data() + offset, count};
  offset += count;
  return result;
}

bool only_nullable_flag(ArrowSchema const& schema) noexcept
{
  return (schema.flags & ~static_cast<std::int64_t>(ARROW_FLAG_NULLABLE)) == 0;
}

bool format_is(ArrowSchema const& schema, char const* expected) noexcept
{
  return schema.format != nullptr && std::strcmp(schema.format, expected) == 0;
}

std::string_view name_of(ArrowSchema const& schema) noexcept
{
  return schema.name == nullptr ? std::string_view{} : std::string_view{schema.name};
}

ArrowSchema const& sole_child(ArrowSchema const& schema)
{
  if (!only_nullable_flag(schema) || schema.dictionary != nullptr ||
      schema.n_children != 1 || schema.children == nullptr ||
      schema.children[0] == nullptr) {
    malformed_layout();
  }
  return *schema.children[0];
}

std::pair<GeoArrowOffsetWidth, GeoArrowListLayout> list_layout(
    ArrowSchema const& schema)
{
  if (format_is(schema, "+l")) {
    return {GeoArrowOffsetWidth::i32, GeoArrowListLayout::offsets};
  }
  if (format_is(schema, "+L")) {
    return {GeoArrowOffsetWidth::i64, GeoArrowListLayout::offsets};
  }
  if (format_is(schema, "+vl")) {
    return {GeoArrowOffsetWidth::i32, GeoArrowListLayout::view};
  }
  if (format_is(schema, "+vL")) {
    return {GeoArrowOffsetWidth::i64, GeoArrowListLayout::view};
  }
  malformed_layout();
}

GeoArrowDimensions dimensions_from_names(
    std::span<std::string_view const> names)
{
  constexpr std::array<std::string_view, 2> xy{"x", "y"};
  constexpr std::array<std::string_view, 3> xyz{"x", "y", "z"};
  constexpr std::array<std::string_view, 3> xym{"x", "y", "m"};
  constexpr std::array<std::string_view, 4> xyzm{"x", "y", "z", "m"};
  if (std::equal(names.begin(), names.end(), xy.begin(), xy.end())) {
    return GeoArrowDimensions::xy;
  }
  if (std::equal(names.begin(), names.end(), xyz.begin(), xyz.end())) {
    return GeoArrowDimensions::xyz;
  }
  if (std::equal(names.begin(), names.end(), xym.begin(), xym.end())) {
    return GeoArrowDimensions::xym;
  }
  if (std::equal(names.begin(), names.end(), xyzm.begin(), xyzm.end())) {
    return GeoArrowDimensions::xyzm;
  }
  malformed_layout();
}

std::pair<GeoArrowCoordinateLayout, GeoArrowDimensions> recognize_coordinates(
    ArrowSchema const& schema)
{
  if (!only_nullable_flag(schema) || schema.dictionary != nullptr) malformed_layout();
  if (format_is(schema, "+s")) {
    if (schema.n_children < 2 || schema.n_children > 4 || schema.children == nullptr) {
      malformed_layout();
    }
    std::array<std::string_view, 4> names{};
    for (std::int64_t index = 0; index < schema.n_children; ++index) {
      auto const* child = schema.children[index];
      if (child == nullptr || !format_is(*child, "g") || !only_nullable_flag(*child) ||
          child->dictionary != nullptr || child->n_children != 0) {
        malformed_layout();
      }
      names[static_cast<std::size_t>(index)] = name_of(*child);
    }
    auto const count = static_cast<std::size_t>(schema.n_children);
    return {GeoArrowCoordinateLayout::separated,
            dimensions_from_names(std::span{names.data(), count})};
  }

  auto const& child = sole_child(schema);
  if (!format_is(child, "g") || !only_nullable_flag(child) ||
      child.dictionary != nullptr || child.n_children != 0) {
    malformed_layout();
  }
  if (format_is(schema, "+w:2")) {
    return {GeoArrowCoordinateLayout::interleaved, GeoArrowDimensions::xy};
  }
  if (format_is(schema, "+w:4")) {
    return {GeoArrowCoordinateLayout::interleaved, GeoArrowDimensions::xyzm};
  }
  if (format_is(schema, "+w:3")) {
    if (name_of(child) == "xyz") {
      return {GeoArrowCoordinateLayout::interleaved, GeoArrowDimensions::xyz};
    }
    if (name_of(child) == "xym") {
      return {GeoArrowCoordinateLayout::interleaved, GeoArrowDimensions::xym};
    }
  }
  malformed_layout();
}

std::pair<GeoArrowFamily, std::uint8_t> family_from_extension(
    std::string_view extension)
{
  constexpr std::array entries{
      std::pair{"geoarrow.point", std::pair{GeoArrowFamily::point, std::uint8_t{0}}},
      std::pair{"geoarrow.linestring", std::pair{GeoArrowFamily::linestring, std::uint8_t{1}}},
      std::pair{"geoarrow.polygon", std::pair{GeoArrowFamily::polygon, std::uint8_t{2}}},
      std::pair{"geoarrow.multipoint", std::pair{GeoArrowFamily::multipoint, std::uint8_t{1}}},
      std::pair{"geoarrow.multilinestring", std::pair{GeoArrowFamily::multilinestring, std::uint8_t{2}}},
      std::pair{"geoarrow.multipolygon", std::pair{GeoArrowFamily::multipolygon, std::uint8_t{3}}},
  };
  for (auto const& [name, value] : entries) {
    if (extension == name) return value;
  }
  malformed_layout();
}

}

std::optional<std::string_view> arrow_metadata_value(
    std::span<char const> metadata, std::string_view key)
{
  if (metadata.empty()) return std::nullopt;
  std::size_t offset{};
  auto const entries = take_u32(metadata, offset);
  if (entries > kMaximumMetadataEntries) malformed_metadata();
  std::optional<std::string_view> result;
  std::array<std::string_view, kMaximumMetadataEntries> seen{};
  for (std::uint32_t index = 0; index < entries; ++index) {
    auto const entry_key = take_text(metadata, offset);
    auto const entry_value = take_text(metadata, offset);
    auto const first = seen.begin();
    auto const last = first + index;
    if (std::find(first, last, entry_key) != last) malformed_metadata();
    seen[index] = entry_key;
    if (entry_key == key) result = entry_value;
  }
  if (offset != metadata.size()) malformed_metadata();
  return result;
}

std::optional<GeoArrowLayout> recognize_geoarrow_layout(
    ArrowSchema const& field, std::span<char const> metadata)
{
  auto const extension = arrow_metadata_value(metadata, kExtensionName);
  if (!extension.has_value() || !extension->starts_with("geoarrow.")) {
    return std::nullopt;
  }
  if (!only_nullable_flag(field) || field.dictionary != nullptr) malformed_layout();
  if (*extension == "geoarrow.wkb") {
    GeoArrowWkbLayout wkb{};
    if (format_is(field, "z")) wkb = GeoArrowWkbLayout::binary;
    if (format_is(field, "Z")) wkb = GeoArrowWkbLayout::large_binary;
    if (format_is(field, "vz")) wkb = GeoArrowWkbLayout::binary_view;
    if (wkb == GeoArrowWkbLayout::none || field.n_children != 0) malformed_layout();
    return GeoArrowLayout{GeoArrowFamily::wkb, GeoArrowCoordinateLayout::none,
                          GeoArrowDimensions::unknown, wkb, 0, {}, {}};
  }

  auto const [family, depth] = family_from_extension(*extension);
  auto const* coordinate_schema = &field;
  GeoArrowLayout result{family, GeoArrowCoordinateLayout::none,
                        GeoArrowDimensions::unknown, GeoArrowWkbLayout::none,
                        depth, {}, {}};
  for (std::uint8_t level = 0; level < depth; ++level) {
    auto const [width, layout] = list_layout(*coordinate_schema);
    result.offset_widths[level] = width;
    result.list_layouts[level] = layout;
    coordinate_schema = &sole_child(*coordinate_schema);
  }
  auto const [coordinate_layout, dimensions] =
      recognize_coordinates(*coordinate_schema);
  result.coordinates = coordinate_layout;
  result.dimensions = dimensions;
  return result;
}

}
