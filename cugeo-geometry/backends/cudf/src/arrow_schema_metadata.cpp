// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "arrow_schema_metadata.hpp"

#include "api_boundary.hpp"
#include "geoarrow_result_schema.hpp"
#include "logical_type_contract.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <limits>
#include <string_view>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::array<std::string_view, 5> kMetadataKeys{
  "spatial-cudf.field-id",
  "spatial-cudf.column-owner-hi",
  "spatial-cudf.column-owner-lo",
  "spatial-cudf.column-version-hi",
  "spatial-cudf.column-version-lo",
};

[[noreturn]] void inconsistent(char const* subject)
{
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
}

void append_i32(std::pmr::vector<char>& output, std::uint32_t value)
{
  if (value > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow metadata length");
  }
  if (output.size() > std::numeric_limits<std::size_t>::max() - sizeof(std::int32_t)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow metadata bytes");
  }
  auto const signed_value = static_cast<std::int32_t>(value);
  auto const offset = output.size();
  output.resize(offset + sizeof(signed_value));
  std::memcpy(output.data() + offset, &signed_value, sizeof(signed_value));
}

void append_bytes(std::pmr::vector<char>& output, std::string_view value)
{
  constexpr auto prefix_size = sizeof(std::int32_t);
  if (value.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
      output.size() > std::numeric_limits<std::size_t>::max() - prefix_size ||
      value.size() >
        std::numeric_limits<std::size_t>::max() - output.size() - prefix_size) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow metadata bytes");
  }
  append_i32(output, static_cast<std::uint32_t>(value.size()));
  output.insert(output.end(), value.begin(), value.end());
}

std::string_view decimal(std::uint64_t value, std::array<char, 20>& storage)
{
  auto const result = std::to_chars(storage.data(), storage.data() + storage.size(), value);
  if (result.ec != std::errc{}) inconsistent("Arrow metadata decimal");
  return {storage.data(), static_cast<std::size_t>(result.ptr - storage.data())};
}

bool identity_zero(cugeo_geometry_cudf_identity value) noexcept
{
  return value.hi == 0 && value.lo == 0;
}

std::pmr::memory_resource* require_resource(std::pmr::memory_resource* value)
{
  if (value == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow metadata resource");
  }
  return value;
}

struct MetadataEntry final {
  std::string_view key;
  std::string_view value;
};

// Storage for the entries type_metadata writes: the entries and the
// GeoArrow extension metadata JSON they may name.
struct TypeMetadataStorage final {
  std::array<MetadataEntry, 4> entries{};
  std::array<char, 64> extension{};
};

// GeoArrow edge topology and opaque stored SRID, without selecting a distance
// metric. A field whose rows decide its SRID has the one SRID they carry, so
// SRID 0 publishes no CRS whatever CRS state the plan began with.
std::string_view extension_metadata(ArrowFieldMetadataSpec const& field,
                                    std::array<char, 64>& storage)
{
  if (field.srid < 0) inconsistent("Arrow export SRID");
  std::size_t size{};
  auto append = [&](std::string_view part) {
    std::copy(part.begin(), part.end(), storage.begin() + size);
    size += part.size();
  };
  append("{");
  auto const geography = field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY;
  if (geography) append(R"("edges":"spherical")");
  if (field.srid != 0) {
    if (geography) append(",");
    std::array<char, 20> digits{};
    append(R"("crs":")");
    append(decimal(static_cast<std::uint64_t>(field.srid), digits));
    append(R"(","crs_type":"srid")");
  }
  append("}");
  return {storage.data(), size};
}

// The type-dependent entries a field adds after its identities, written to
// `storage` when they depend on the field.
std::span<MetadataEntry const> type_metadata(ArrowFieldMetadataSpec const& field,
                                             TypeMetadataStorage& storage)
{
  static constexpr std::array<MetadataEntry, 1> numeric{
    {{"spatial-cudf.logical-type", "numeric"}}};
  static constexpr std::array<MetadataEntry, 1> ewkb{
    {{"spatial-cudf.geometry-encoding", "ewkb"}}};
  if (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) return numeric;
  if (spatial_logical_type(field.logical_type)) {
    if (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR) {
      if (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
        if (field.geometry_crs_state != CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL || field.srid != 0) return ewkb;
        storage.entries[0] = {"ARROW:extension:name", "geoarrow.wkb"};
        storage.entries[1] = {"ARROW:extension:metadata", R"({"crs":null})"};
        storage.entries[2] = ewkb[0];
        return {storage.entries.data(), 3};
      }
      storage.entries[0] = ewkb[0];
      storage.entries[1] = {"spatial-cudf.logical-type", "geography"};
      storage.entries[2] = {"ARROW:extension:name", "geoarrow.wkb"};
      storage.entries[3] = {"ARROW:extension:metadata", extension_metadata(field, storage.extension)};
      return storage.entries;
    }
    if (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB ||
        field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
      auto const name = field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB
                          ? std::string_view{"geoarrow.wkb"}
                          : geoarrow_extension_name(field.geometry_type);
      storage.entries[0] = {"ARROW:extension:name", name};
      storage.entries[1] = {"ARROW:extension:metadata", extension_metadata(field, storage.extension)};
      if (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
        storage.entries[2] = {"spatial-cudf.logical-type", "geography"};
        return {storage.entries.data(), 3};
      }
      return {storage.entries.data(), 2};
    }
  }
  return {};
}

void append_entries(std::pmr::vector<char>& output, std::span<MetadataEntry const> entries)
{
  for (auto const& entry : entries) {
    append_bytes(output, entry.key);
    append_bytes(output, entry.value);
  }
}

}

std::pmr::vector<char> arrow_type_metadata(std::pmr::memory_resource* resource,
                                           ArrowFieldMetadataSpec const& field)
{
  std::pmr::vector<char> output(require_resource(resource));
  TypeMetadataStorage storage{};
  auto const entries = type_metadata(field, storage);
  append_i32(output, static_cast<std::uint32_t>(entries.size()));
  append_entries(output, entries);
  return output;
}

std::uint64_t arrow_decimal_bytes(ArrowFieldMetadataSpec const& field)
{
  auto const stored = decimal_value_bytes(field.decimal_precision);
  if (field.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL || stored == 0 || field.decimal_scale < 0 ||
      field.decimal_scale > field.decimal_precision) {
    inconsistent("Arrow export decimal");
  }
  switch (field.decimal_width) {
    case CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION: return stored;
    case CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128: return 16;
    default: inconsistent("Arrow export decimal width");
  }
}

std::string_view arrow_field_format(ArrowFieldMetadataSpec const& field, bool published,
                                    std::array<char, 32>& storage)
{
  auto const unit = [&](char milli, char micro) {
    if (field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) return milli;
    if (field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) return micro;
    inconsistent("Arrow export time unit");
  };
  switch (field.logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return "b";
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return "i";
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64: return "l";
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return "g";
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return "tdD";
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP: {
      if (field.timestamp_adjusted_to_utc != CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE &&
          field.timestamp_adjusted_to_utc != CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE) {
        inconsistent("Arrow export timestamp adjustment");
      }
      std::string_view const zone =
        field.timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE ? "UTC" : "";
      storage = {'t', 's', unit('m', 'u'), ':'};
      std::copy(zone.begin(), zone.end(), storage.begin() + 4);
      storage[4 + zone.size()] = '\0';
      return {storage.data(), 4 + zone.size()};
    }
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      storage = {'t', 'D', unit('m', 'u'), '\0'};
      return {storage.data(), 3};
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL: {
      auto const bytes = arrow_decimal_bytes(field);
      std::array<char, 20> precision{};
      std::array<char, 20> scale{};
      auto const p = decimal(static_cast<std::uint64_t>(field.decimal_precision), precision);
      auto const q = decimal(static_cast<std::uint64_t>(field.decimal_scale), scale);
      std::size_t size{};
      for (auto const part : {std::string_view{"d:"}, p, std::string_view{","}, q,
                              std::string_view{bytes == 8 ? ",64" : ""}}) {
        std::copy(part.begin(), part.end(), storage.begin() + size);
        size += part.size();
      }
      storage[size] = '\0';
      return {storage.data(), size};
    }
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC: return "U";
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY:
      if (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
        if (!geoarrow_type_valid(field.geometry_type)) inconsistent("Arrow export GeoArrow type");
        return published ? geoarrow_top_format(field.geometry_type) : "+s";
      }
      if (field.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR &&
          field.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB) {
        inconsistent("Arrow export geometry layout");
      }
      [[fallthrough]];
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY: return published ? "Z" : "U";
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "Arrow export logical type");
  }
}

ArrowSchemaMetadataPatch::ArrowSchemaMetadataPatch(
  std::pmr::memory_resource* resource,
  std::span<ArrowFieldMetadataSpec const> fields)
    : fields_(require_resource(resource)), formats_(resource), format_ranges_(resource),
      names_(resource), name_ranges_(resource), metadata_(resource),
      metadata_ranges_(resource), captured_(resource)
{
  fields_.reserve(fields.size());
  format_ranges_.reserve(fields.size());
  name_ranges_.reserve(fields.size());
  metadata_ranges_.reserve(fields.size());
  captured_.reserve(fields.size());

  std::size_t name_bytes{};
  for (auto const& field : fields) {
    if (field.nullable > 1) inconsistent("Arrow field nullability");
    std::array<char, 32> format{};
    auto const published = arrow_field_format(field, true, format);
    format_ranges_.push_back({formats_.size(), published.size()});
    formats_.insert(formats_.end(), published.begin(), published.end());
    formats_.push_back('\0');
    if (identity_zero(field.column_owner) || identity_zero(field.column_version)) {
      inconsistent("Arrow column identity");
    }
    if (field.name.size() > CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow field name");
    }
    if (std::find(field.name.begin(), field.name.end(), std::uint8_t{}) !=
        field.name.end()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                        "Arrow field name contains NUL");
    }
    if (field.name.size() > std::numeric_limits<std::size_t>::max() - name_bytes) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow field names");
    }
    name_bytes += field.name.size();
  }
  names_.reserve(name_bytes);

  for (auto const& field : fields) {
    auto copied = field;
    auto const name_offset = names_.size();
    names_.insert(names_.end(), field.name.begin(), field.name.end());
    name_ranges_.push_back({name_offset, field.name.size()});
    copied.name = {};
    fields_.push_back(copied);

    auto const metadata_offset = metadata_.size();
    TypeMetadataStorage entries{};
    auto const extra = type_metadata(field, entries);
    append_i32(metadata_, static_cast<std::uint32_t>(kMetadataKeys.size() + extra.size()));
    std::array<std::uint64_t, 5> const values{
      field.field_id, field.column_owner.hi, field.column_owner.lo,
      field.column_version.hi, field.column_version.lo};
    for (std::size_t index = 0; index < kMetadataKeys.size(); ++index) {
      append_bytes(metadata_, kMetadataKeys[index]);
      std::array<char, 20> digits{};
      append_bytes(metadata_, decimal(values[index], digits));
    }
    append_entries(metadata_, extra);
    metadata_ranges_.push_back(
      {metadata_offset, metadata_.size() - metadata_offset});
  }
}

void ArrowSchemaMetadataPatch::validate_and_capture(ArrowSchema& root)
{
  if (prepared_) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow schema already captured");
  }
  if (root.release == nullptr) inconsistent("libcudf Arrow schema root release");
  if (root.format == nullptr || std::strcmp(root.format, "+s") != 0) {
    inconsistent("libcudf Arrow schema root format");
  }
  if ((root.flags & ~static_cast<std::int64_t>(ARROW_FLAG_NULLABLE)) != 0) {
    inconsistent("libcudf Arrow schema root flags");
  }
  if (root.dictionary != nullptr) {
    inconsistent("libcudf Arrow schema root dictionary");
  }
  if (root.n_children < 0 ||
      static_cast<std::uint64_t>(root.n_children) != fields_.size()) {
    inconsistent("libcudf Arrow schema root children count");
  }
  if ((root.n_children == 0) != (root.children == nullptr)) {
    inconsistent("libcudf Arrow schema root children pointer");
  }

  for (std::size_t index = 0; index < fields_.size(); ++index) {
    auto* child = root.children[index];
    std::array<char, 32> storage{};
    auto const format = arrow_field_format(fields_[index], false, storage);
    auto const name_range = name_ranges_[index];
    auto const* name = name_range.size == 0 ? nullptr :
      names_.data() + name_range.offset;
    if (child == nullptr || child->release == nullptr || child->format == nullptr ||
        std::string_view{child->format} != format || child->name == nullptr ||
        child->dictionary != nullptr || child->n_children != 0 ||
        child->children != nullptr ||
        (child->flags & ~static_cast<std::int64_t>(ARROW_FLAG_NULLABLE)) != 0 ||
        (name_range.size != 0 &&
         std::memcmp(child->name, name, name_range.size) != 0) ||
        child->name[name_range.size] != '\0') {
      inconsistent("libcudf Arrow field schema");
    }
  }
  for (std::size_t index = 0; index < fields_.size(); ++index) {
    auto* child = root.children[index];
    captured_.push_back({child, child->metadata, child->format, child->flags});
    if (fields_[index].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
      auto& captured = captured_.back();
      captured.geoarrow_count =
        make_geoarrow_schema_children(captured_.get_allocator().resource(),
                                      fields_[index].geometry_type, captured.geoarrow_children);
    }
  }
  root_ = &root;
  original_root_flags_ = root.flags;
  prepared_ = true;
}

bool ArrowSchemaMetadataPatch::commit() noexcept
{
  if (!prepared_ || committed_ || root_ == nullptr ||
      captured_.size() != fields_.size()) return false;
  root_->flags = 0;
  for (std::size_t index = 0; index < fields_.size(); ++index) {
    auto* child = captured_[index].schema;
    auto const range = metadata_ranges_[index];
    child->flags = fields_[index].nullable == 0 ? 0 : ARROW_FLAG_NULLABLE;
    child->metadata = metadata_.data() + range.offset;
    child->format = formats_.data() + format_ranges_[index].offset;
    if (captured_[index].geoarrow_count != 0) {
      child->n_children = captured_[index].geoarrow_count;
      child->children = captured_[index].geoarrow_children;
    }
  }
  committed_ = true;
  return true;
}

void ArrowSchemaMetadataPatch::release_geoarrow_children() noexcept
{
  auto* resource = captured_.get_allocator().resource();
  for (auto& child : captured_) {
    free_geoarrow_schema_children(resource, child.geoarrow_children, child.geoarrow_count);
    child.geoarrow_count = 0;
  }
}

ArrowSchemaMetadataPatch::~ArrowSchemaMetadataPatch()
{
  restore();
  release_geoarrow_children();
}

void ArrowSchemaMetadataPatch::restore() noexcept
{
  if (!committed_) return;
  root_->flags = original_root_flags_;
  for (auto const& child : captured_) {
    child.schema->metadata = child.original_metadata;
    child.schema->format = child.original_format;
    child.schema->flags = child.original_flags;
    if (child.geoarrow_count != 0) {
      child.schema->n_children = 0;
      child.schema->children = nullptr;
    }
  }
  committed_ = false;
  release_geoarrow_children();
}

std::span<char const> ArrowSchemaMetadataPatch::metadata(
  std::size_t index) const noexcept
{
  if (index >= metadata_ranges_.size()) return {};
  auto const range = metadata_ranges_[index];
  return {metadata_.data() + range.offset, range.size};
}

std::uint64_t arrow_device_export_bytes(
  std::uint64_t rows, std::span<ArrowFieldMetadataSpec const> fields)
{
  if (rows > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow export rows");
  }
  std::uint64_t boolean_count{};
  std::uint64_t empty_offsets{};
  std::uint64_t widened{};
  for (auto const& field : fields) {
    if (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) continue;
    switch (field.logical_type) {
      case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: boolean_count += rows != 0 ? 1 : 0; break;
      case CUGEO_GEOMETRY_CUDF_TYPE_INT32: case CUGEO_GEOMETRY_CUDF_TYPE_INT64: case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
      case CUGEO_GEOMETRY_CUDF_TYPE_DATE: case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP: case CUGEO_GEOMETRY_CUDF_TYPE_DURATION: break;
      case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
        if (rows != 0 && arrow_decimal_bytes(field) != decimal_value_bytes(field.decimal_precision)) {
          // rows <= INT32_MAX (above), so one column's bytes fit.
          if (widened > std::numeric_limits<std::uint64_t>::max() - rows * 16u) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow Decimal export bytes");
          }
          widened += rows * 16u;
        }
        break;
      case CUGEO_GEOMETRY_CUDF_TYPE_TEXT: case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC: case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
      case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY:
      case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY: empty_offsets += rows == 0 ? 1 : 0; break;
      default:
        throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "Arrow export logical type");
    }
  }
  // A zero-row offsets buffer and a widened Decimal never share an export.
  auto const owned_bytes = empty_offsets * sizeof(std::int64_t) + widened;
  if (boolean_count == 0) return owned_bytes;
  // ::cudf::bitmask_allocation_size_bytes uses Arrow's 64-byte padding.
  auto const bitmap_bytes = ((rows + 511u) / 512u) * 64u;
  if (bitmap_bytes > std::numeric_limits<std::uint64_t>::max() / boolean_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow BOOL export bytes");
  }
  auto const retained = bitmap_bytes * boolean_count;
  constexpr std::uint64_t temporary = sizeof(std::int32_t);
  if (retained > std::numeric_limits<std::uint64_t>::max() - temporary - owned_bytes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Arrow BOOL export peak bytes");
  }
  return owned_bytes + retained + temporary;
}

}
