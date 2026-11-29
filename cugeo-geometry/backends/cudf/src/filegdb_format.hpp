// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail::filegdb {

enum class FieldType : std::uint8_t {
  Int16,
  Int32,
  Float32,
  Float64,
  String,
  DateTime,
  ObjectID,
  Geometry,
  Binary,
  Raster,
  Guid,
  GlobalID,
  Xml,
  Int64,
  DateOnly,
  TimeOnly,
  DateTimeOffset
};

struct Grid final {
  double x_origin{}, y_origin{}, xy_scale{}, xy_tolerance{};
  std::optional<double> m_origin, m_scale, m_tolerance;
  std::optional<double> z_origin, z_scale, z_tolerance;
};

struct Geometry final {
  std::string crs_wkt;
  bool crs_known{};
  Grid grid;
  // XY bounds (xmin, ymin, xmax, ymax), then Z and M bounds when declared.
  std::vector<double> extent;
  std::vector<double> spatial_grids;
};

struct Field final {
  std::string name, alias;
  FieldType type{};
  std::uint32_t width{};
  bool nullable{}, required{}, editable{};
  std::optional<std::uint32_t> null_bit;
  std::vector<std::uint8_t> default_value;
  std::optional<Geometry> geometry;
  std::string raster_column;
  std::uint8_t raster_storage{};
};

struct TableHeader final {
  std::uint32_t live_rows{}, maximum_buffer{};
  std::uint64_t file_bytes{}, descriptor_offset{};
};

struct Schema final {
  TableHeader table;
  std::uint32_t descriptor_version{}, layer_flags{}, nullable_fields{};
  std::uint64_t descriptor_end{};
  std::vector<Field> fields;
  std::uint8_t geometry_type() const noexcept { return layer_flags & 0xff; }
  bool strings_utf8() const noexcept { return (layer_flags & 0x100) != 0; }
  bool has_z() const noexcept { return (layer_flags & 0x80000000u) != 0; }
  bool has_m() const noexcept { return (layer_flags & 0x40000000u) != 0; }
};

// Decodes bounded UTF-16LE metadata; malformed text raises CUGEO_GEOMETRY_CUDF_IO_ERROR.
// Allocating host entry points raise HostAllocationFailed on host exhaustion.
std::string decode_utf16(std::span<std::uint8_t const> bytes);

// All reads are bounded; corrupt metadata raises CUGEO_GEOMETRY_CUDF_IO_ERROR. Unknown
// layouts/flag semantics raise CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. No row payload is decoded.
TableHeader parse_table_header(std::span<std::uint8_t const> bytes, std::uint64_t file_bytes);
// descriptor includes its four-byte length prefix and no row bytes.
Schema parse_schema(TableHeader const& table, std::span<std::uint8_t const> descriptor);
// CUGEO_GEOMETRY_CUDF_FAMILY_* and CUGEO_GEOMETRY_CUDF_AXES_* declarations; unsupported families have mask 0.
std::uint32_t family_mask(Schema const& schema) noexcept;
std::uint32_t axes(Schema const& schema) noexcept;

struct RowSpan final {
  std::uint32_t object_id{};
  std::uint64_t offset{};
  std::uint32_t bytes{};
  bool operator==(RowSpan const&) const = default;
};

// Reads exactly out.size() bytes at a table-relative offset; I/O failures
// raise CUGEO_GEOMETRY_CUDF_IO_ERROR. RowSpan addresses the payload, excluding its prefix.
using TableReader = std::function<void(std::uint64_t, std::span<std::uint8_t>)>;
// Returns live rows in original ObjectID order. Space is proportional to
// live rows, never maximum ObjectID. No row payload or device work is read.
std::vector<RowSpan> parse_index(Schema const& schema, std::span<std::uint8_t const> index,
                                 TableReader const& read);

}
