// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct SourceColumnMetadata final {
  std::string name;
  std::uint32_t source_type{CUGEO_GEOMETRY_CUDF_SOURCE_OTHER};
  std::uint32_t logical_type{CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE};
  std::int32_t decimal_precision{};
  std::int32_t decimal_scale{};
  // Bytes a fixed-width Parquet decimal stores per value: 4 for INT32, 8 for
  // INT64, the length of a FIXED_LEN_BYTE_ARRAY; 0 for any other column.
  std::int32_t decimal_storage_bytes{};
  std::uint32_t time_unit{CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE};
  std::uint32_t timestamp_adjusted_to_utc{
      CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE};
  cugeo_geometry_cudf_digest256 type_digest{};
  bool nullable{true};
  bool geometry{};
  bool primary_geometry{};
  std::uint32_t geometry_family_mask{};
  std::uint32_t geometry_axes{};
  std::int32_t geometry_srid{};
  // Observed (never declared) WKB families bounded by row-group statistics
  // and their CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_* (wkb_statistics.hpp).
  std::uint32_t statistics_family_mask{};
  std::uint32_t statistics_axes_mask{};
  std::uint32_t statistics_coverage{CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_NONE};
  std::string geometry_encoding;
  std::string geometry_crs;
  // CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_* and CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_* of a GeoParquet column.
  std::uint32_t geometry_edges{CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_NONE};
  std::uint32_t geometry_crs_state{CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE};
  std::uint32_t geometry_crs_format{CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE};
  // cugeo_geometry_cudf_parquet_column_info.geometry_record_labels: observed by a
  // registration's EWKB SRID scan (arrow_table_import.cpp SridScans).
  bool geometry_record_labels{};
  // Parquet leaf paths whose column-chunk statistics bound this geometry
  // column per row group, in the order {lower x, lower y, upper x, upper y}
  // (GeoParquet 1.1 covering bbox xmin/ymin/xmax/ymax, or the native point
  // encoding's x/y/x/y). Empty when the column has no usable bounds: no
  // covering and no point encoding, a malformed covering, or spherical edges.
  std::vector<std::vector<std::string>> bbox_leaves;
};

// Resolves only an opaque stored SRID through the shared captured catalog.
// Full source definitions remain untouched; an unmapped SRID remains opaque.
void resolve_source_srid(SourceColumnMetadata&);

// Canonical ordinary identity, or the existing native opaque source-type
// identity. Host metadata exhaustion raises HostAllocationFailed.
cugeo_geometry_cudf_digest256 source_type_digest(SourceColumnMetadata const&);

struct SourceKeyValueMetadata final {
  std::uint64_t source_index{};
  std::string key;
  std::string value;
};

struct SourceTableMetadata final {
  std::string path;
  std::vector<std::string> paths;
  std::string geoparquet;
  // Rows of the table this metadata describes. For a complete read this is
  // the dataset row count; for a filtered read it is the selected row count.
  std::uint64_t source_row_count{};
  std::vector<SourceColumnMetadata> columns;
  std::vector<SourceKeyValueMetadata> key_values;
  // Per dataset file (in `paths` order), each Parquet row group's row count in
  // file order. Recorded from the footers when the source is opened.
  std::vector<std::vector<std::uint64_t>> row_group_rows;
  // Filtered row domain, set by a filtered projected read and kept by a
  // selection of its table: the complete dataset row count and each table
  // row's original dataset row ordinal (strictly increasing, one per table
  // row). source_rows views the immutable ordinals source_rows_owner holds,
  // which the read and every selection of its table share.
  bool filtered{};
  std::uint64_t dataset_row_count{};
  std::shared_ptr<std::vector<std::uint64_t> const> source_rows_owner;
  std::span<std::uint64_t const> source_rows;
  // Contiguous row-range domain, set only by a row-range projected read: the
  // table holds dataset rows [first_source_row, first_source_row +
  // source_row_count) in order; dataset_row_count is the complete dataset.
  bool row_range{};
  std::uint64_t first_source_row{};
};

inline cugeo_geometry_cudf_bytes borrowed_bytes(std::string const& value) noexcept {
  if (value.empty()) return {};
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

// The cugeo_geometry_cudf_parquet_column_info payload of one source column; bytes borrow
// from `column`. The header is the caller's.
inline void write_source_column_info(SourceColumnMetadata const& column,
                                     std::uint64_t ordinal,
                                     cugeo_geometry_cudf_parquet_column_info* output) noexcept {
  output->ordinal = ordinal;
  output->source_type = column.source_type;
  output->logical_type = column.logical_type;
  output->nullable = static_cast<std::uint32_t>(column.nullable);
  output->is_geometry = static_cast<std::uint32_t>(column.geometry);
  output->geometry_family_mask = column.geometry_family_mask;
  output->geometry_axes = column.geometry_axes;
  output->geometry_srid = column.geometry_srid;
  output->statistics_family_mask = column.statistics_family_mask;
  output->statistics_axes_mask = column.statistics_axes_mask;
  output->statistics_coverage = column.statistics_coverage;
  output->decimal_precision = column.decimal_precision;
  output->decimal_scale = column.decimal_scale;
  output->time_unit = column.time_unit;
  output->timestamp_adjusted_to_utc = column.timestamp_adjusted_to_utc;
  output->type_digest = column.type_digest;
  output->name = borrowed_bytes(column.name);
  output->geometry_encoding = borrowed_bytes(column.geometry_encoding);
  output->geometry_crs = borrowed_bytes(column.geometry_crs);
  output->bbox_prunable = column.bbox_leaves.size() == 4 ? 1u : 0u;
  output->geometry_edges = column.geometry_edges;
  output->geometry_crs_state = column.geometry_crs_state;
  output->geometry_crs_format = column.geometry_crs_format;
  output->primary_geometry = column.primary_geometry ? 1u : 0u;
  output->geometry_record_labels = column.geometry_record_labels ? 1u : 0u;
}

}
