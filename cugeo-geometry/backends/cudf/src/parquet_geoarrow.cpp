// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_geoarrow.hpp"

#include "api_boundary.hpp"

#include <cudf/column/column_view.hpp>
#include <array>
#include <string_view>

namespace cugeo::geometry::cudf::detail {

std::optional<GeoArrowFamily> parquet_geoarrow_family(SourceColumnMetadata const& column) noexcept {
  if (!column.geometry) return std::nullopt;
  constexpr std::array entries{
      std::pair{"point", GeoArrowFamily::point},
      std::pair{"linestring", GeoArrowFamily::linestring},
      std::pair{"polygon", GeoArrowFamily::polygon},
      std::pair{"multipoint", GeoArrowFamily::multipoint},
      std::pair{"multilinestring", GeoArrowFamily::multilinestring},
      std::pair{"multipolygon", GeoArrowFamily::multipolygon}};
  for (auto const& [name, family] : entries)
    if (column.geometry_encoding == name) return family;
  return std::nullopt;
}

std::uint32_t parquet_geoarrow_axes(::cudf::io::column_name_info const& names) {
  auto const* node = &names;
  while (node->children.size() == 2 && node->children[0].name != "x")
    node = &node->children[1];
  if (node->children.size() < 2 || node->children.size() > 4 ||
      node->children[0].name != "x" || node->children[1].name != "y")
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "native GeoParquet coordinate names");
  auto axes = std::uint32_t{CUGEO_GEOMETRY_CUDF_AXES_XY};
  if (node->children.size() == 3) {
    if (node->children[2].name == "z") {
      axes = CUGEO_GEOMETRY_CUDF_AXES_XYZ;
    } else if (node->children[2].name == "m") {
      axes = CUGEO_GEOMETRY_CUDF_AXES_XYM;
    } else {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "native GeoParquet ordinate");
    }
  } else if (node->children.size() == 4) {
    if (node->children[2].name != "z" || node->children[3].name != "m")
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "native GeoParquet ordinates");
    axes = CUGEO_GEOMETRY_CUDF_AXES_XYZM;
  }
  return axes;
}

GeoArrowInput describe_parquet_geoarrow(
    SourceColumnMetadata const& metadata, ::cudf::column_view const& column,
    ::cudf::io::column_name_info const& names) {
  auto const family = parquet_geoarrow_family(metadata);
  if (!family) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "unsupported native GeoParquet encoding");
  if (metadata.geometry_edges != CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR)
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "native GeoParquet column " + metadata.name +
                                             " has nonplanar edges");
  auto current = column;
  auto const* node = &names;
  while (current.type().id() == ::cudf::type_id::LIST) {
    if (current.num_children() != 2 || node->children.size() != 2)
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "native GeoParquet list " + metadata.name);
    current = current.child(1);
    node = &node->children[1];
  }
  if (current.type().id() != ::cudf::type_id::STRUCT || node->children.size() < 2 ||
      node->children.size() > 4 || node->children[0].name != "x" || node->children[1].name != "y")
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "native GeoParquet coordinates " + metadata.name);
  auto const axes = parquet_geoarrow_axes(names);
  auto const dimensions = axes == CUGEO_GEOMETRY_CUDF_AXES_XYZ ? GeoArrowDimensions::xyz
                          : axes == CUGEO_GEOMETRY_CUDF_AXES_XYM ? GeoArrowDimensions::xym
                          : axes == CUGEO_GEOMETRY_CUDF_AXES_XYZM ? GeoArrowDimensions::xyzm
                                                   : GeoArrowDimensions::xy;
  if (metadata.geometry_axes != 0 && metadata.geometry_axes != axes)
    throw StatusError(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, "native GeoParquet declared axes " + metadata.name);
  return {column, *family, dimensions};
}

}
