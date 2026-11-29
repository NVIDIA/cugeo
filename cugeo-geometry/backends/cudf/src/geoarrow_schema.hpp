// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace cugeo::geometry::cudf::detail {

enum class GeoArrowFamily : std::uint8_t {
  wkb,
  point,
  linestring,
  polygon,
  multipoint,
  multilinestring,
  multipolygon,
};

enum class GeoArrowCoordinateLayout : std::uint8_t {
  none,
  interleaved,
  separated,
};

enum class GeoArrowDimensions : std::uint8_t {
  unknown,
  xy,
  xyz,
  xym,
  xyzm,
};

enum class GeoArrowOffsetWidth : std::uint8_t {
  none,
  i32,
  i64,
};

enum class GeoArrowListLayout : std::uint8_t {
  none,
  offsets,
  view,
};

enum class GeoArrowWkbLayout : std::uint8_t {
  none,
  binary,
  large_binary,
  binary_view,
};

struct GeoArrowLayout final {
  GeoArrowFamily family{};
  GeoArrowCoordinateLayout coordinates{};
  GeoArrowDimensions dimensions{};
  GeoArrowWkbLayout wkb{};
  std::uint8_t offset_depth{};
  // Outer geometry offsets first, followed by each nested child level.
  std::array<GeoArrowOffsetWidth, 3> offset_widths{};
  std::array<GeoArrowListLayout, 3> list_layouts{};
};

// Parse one bounded Arrow binary metadata blob. Malformed or duplicate-key
// metadata is rejected rather than partially interpreted. The returned view
// borrows from metadata and is valid only while the caller keeps it alive.
[[nodiscard]] std::optional<std::string_view> arrow_metadata_value(
    std::span<char const> metadata, std::string_view key);

// Return no value for an ordinary Arrow field. A field declaring a GeoArrow
// extension is either recognized as one supported physical layout or rejected
// with StatusError. Extension JSON (CRS and edge interpretation) is a separate
// semantic-admission concern and is intentionally not interpreted here.
// The schema and metadata are borrowed for this call; no release callback is
// invoked and no pointer is retained in the returned value.
[[nodiscard]] std::optional<GeoArrowLayout> recognize_geoarrow_layout(
    ArrowSchema const& field, std::span<char const> metadata);

}
