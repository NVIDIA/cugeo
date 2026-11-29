// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_source_internal.hpp"
#include "api_boundary.hpp"
#include "geometry_literal_contract.hpp"
#include "parquet_geoarrow.hpp"
#include <cugeo/geometry/metadata/geoarrow.h>
#include <algorithm>
namespace cugeo::geometry::cudf::detail::parquet_source_internal {
std::string geoparquet_declaration(std::string_view geo) {
  try { return cugeo::geometry::metadata::datasetDeclaration(geo); }
  catch (const cugeo::geometry::metadata::Error& error) { throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,error.what()); }
}
std::string pandas_declaration(std::string_view pandas) {
  try { return cugeo::geometry::metadata::pandasDatasetDeclaration(pandas); }
  catch (const cugeo::geometry::metadata::Error& error) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,std::string{"Parquet pandas metadata: "}+error.what());
  }
}
void apply_geoparquet(SourceTableMetadata& result) {
  std::vector<cugeo::geometry::metadata::Column> declarations;
  try { declarations=cugeo::geometry::metadata::parseGeoParquet(result.geoparquet); }
  catch (const cugeo::geometry::metadata::Error& error) { throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,error.what()); }
  static_assert(uint32_t(CUGEO_GEOMETRY_CUDF_FAMILY_POINT)==uint32_t(cugeo::geometry::metadata::Point) &&
      uint32_t(CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING)==uint32_t(cugeo::geometry::metadata::LineString) &&
      uint32_t(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON)==uint32_t(cugeo::geometry::metadata::Polygon) &&
      uint32_t(CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT)==uint32_t(cugeo::geometry::metadata::MultiPoint) &&
      uint32_t(CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING)==uint32_t(cugeo::geometry::metadata::MultiLineString) &&
      uint32_t(CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON)==uint32_t(cugeo::geometry::metadata::MultiPolygon) &&
      uint32_t(CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION)==uint32_t(cugeo::geometry::metadata::GeometryCollection));
  for (const auto& declared:declarations) {
    auto found=std::find_if(result.columns.begin(),result.columns.end(),
        [&](const auto& column){return column.name==declared.name;});
    if (found==result.columns.end()) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,"GeoParquet metadata names a missing column");
    auto& column=*found;
    if (declared.encoding=="WKB") {
      if (column.source_type!=CUGEO_GEOMETRY_CUDF_SOURCE_BINARY)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,"GeoParquet WKB column is not Parquet binary");
      column.logical_type=CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
    }
    column.geometry=true; column.geometry_encoding=declared.encoding;
    column.primary_geometry=declared.primary;
    column.geometry_family_mask=declared.family_mask;
    column.geometry_axes=static_cast<uint32_t>(declared.axes);
    column.geometry_crs_state=static_cast<uint32_t>(declared.crs);
    column.geometry_crs=declared.crs_json;
    column.geometry_crs_format=declared.crs_json.empty() ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON;
    column.geometry_srid=canonical_postgis_srid(cugeo::geometry::metadata::postgisSrid(declared).value_or(0));
    column.geometry_edges=static_cast<uint32_t>(declared.edges);
    column.bbox_leaves=declared.bbox_leaves;
    if (parquet_geoarrow_family(column)) {
      if (declared.family_mask == 0) column.geometry_axes = 0;
      column.logical_type=CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
      column.type_digest=source_type_digest(column);
    }
  }
}
}
