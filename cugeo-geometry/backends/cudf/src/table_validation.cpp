// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The table descriptor preflight. The Rust mirror
// (crates/execution/src/data/c_abi/validate_tables.rs) makes the same
// checks in the same order, so both report one status for any descriptor;
// crates/cases/tests/cases/table_preflight_parity.rs runs both over
// one case table.

#include "table_validation.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "logical_type_contract.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <span>
#include <unordered_map>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::uint64_t kMaximumRows =
    static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
constexpr std::uint32_t kKnownGeometryFamilies = 0x7fu;
// CU_STREAM_LEGACY of cuda.h, which the descriptor-validation build lacks.
constexpr std::uintptr_t kLegacyStream = 0x1;

template <class T>
std::span<T const> records(T const* pointer, std::uint64_t count,
                           char const* subject) {
  std::size_t size{};
  if (!to_size(count, size)) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  if ((size == 0) != (pointer == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, subject);
  }
  return {pointer, size};
}

void require_reserved(std::uint64_t const* values, std::size_t count,
                      char const* subject) {
  if (!reserved_zero(values, count)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, subject);
  }
}

void require_identity(cugeo_geometry_cudf_identity const& identity, char const* subject) {
  if (identity.hi == 0 && identity.lo == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY, subject);
  }
}

void require_digest(cugeo_geometry_cudf_digest256 const& digest, char const* subject) {
  if (!digest_nonzero(digest)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, subject);
  }
}

void validate_logical_type_contract(std::uint32_t logical_type,
                                    std::int32_t decimal_precision,
                                    std::int32_t decimal_scale,
                                    std::uint32_t time_unit,
                                    std::uint32_t timestamp_adjusted_to_utc,
                                    cugeo_geometry_cudf_digest256 const& type_digest,
                                    std::uint32_t nullable,
                                    char const* subject) {
  bool const no_decimal = decimal_precision == 0 && decimal_scale == 0;
  bool const no_time = time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE &&
                       timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
  // The Rust mirror refuses an absent type before reading its digest.
  if (logical_type == 0) throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, subject);
  if (!digest_nonzero(type_digest)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, subject);
  }
  bool valid = nullable <= 1;
  switch (logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: case CUGEO_GEOMETRY_CUDF_TYPE_INT32: case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: case CUGEO_GEOMETRY_CUDF_TYPE_TEXT: case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY: case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY: case CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC: case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
      valid = valid && no_decimal && no_time;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      valid = valid && decimal_precision >= 1 && decimal_precision <= 38 &&
              decimal_scale >= 0 && decimal_scale <= decimal_precision && no_time;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      valid = valid && no_decimal &&
              (time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
               time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) &&
              timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      valid = valid && no_decimal &&
              (time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
               time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) &&
              timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
      break;
    default: valid = false; break;
  }
  if (!valid) throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, subject);
  if (logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
      logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY &&
      logical_type != CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE &&
      !canonical_value_type_digest_equal(
          logical_type, decimal_precision, decimal_scale, time_unit,
          timestamp_adjusted_to_utc, nullable, type_digest)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, subject);
  }
}

TableTextIndex copy_text(cugeo_geometry_cudf_bytes bytes, bool required,
                         TablePreflight& result, char const* subject) {
  require_bytes(bytes, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, required, subject);
  std::size_t amount{};
  if (!to_size(bytes.size, amount)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  }
  std::size_t end{};
  if (!checked_add(result.text.size(), amount, end) ||
      end > CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "table metadata text ceiling");
  }
  TableTextIndex index{result.text.size(), amount};
  if (amount != 0) result.text.insert(result.text.end(), bytes.data, bytes.data + amount);
  return index;
}

std::uint64_t fixed_width_extent(std::uint32_t logical_type,
                                 std::int32_t decimal_precision,
                                 std::uint64_t rows) {
  auto const width = fixed_value_bytes(logical_type, decimal_precision);
  if (width == 0) throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "fixed-width logical type");
  std::uint64_t extent{};
  if (!checked_mul(rows, width, extent)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "fixed-width value extent");
  }
  return extent;
}

void require_pointer_length(void const* pointer, std::uint64_t actual,
                            std::uint64_t expected, char const* subject) {
  if (actual != expected || (expected == 0) != (pointer == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, subject);
  }
}

ValidityPreflight validate_validity(cugeo_geometry_cudf_validity_desc const& validity,
                                    std::uint64_t rows, bool nullable) {
  require_header(validity, "validity");
  if (validity.reserved0 != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "validity");
  }
  require_reserved(validity.reserved, std::size(validity.reserved), "validity");
  if (!nullable && validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, "nonnullable validity");
  }

  ValidityPreflight result{validity.encoding, validity.byte_length,
                           validity.bit_offset, 0,
                           reinterpret_cast<std::uintptr_t>(validity.data)};
  switch (validity.encoding) {
    case CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID:
      if (validity.data != nullptr || validity.byte_length != 0 ||
          validity.bit_offset != 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, "all-valid validity");
      }
      return result;
    case CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW:
      if (validity.bit_offset != 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, "byte validity offset");
      }
      require_pointer_length(validity.data, validity.byte_length, rows,
                             "byte validity");
      result.required_bytes = rows;
      return result;
    case CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0: {
      std::uint64_t end{};
      std::uint64_t rounded{};
      if (!checked_add(validity.bit_offset, rows, end) ||
          !checked_add(end, std::uint64_t{7}, rounded)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "validity bit extent");
      }
      result.required_bytes = rounded / 8;
      if (validity.byte_length < result.required_bytes ||
          (validity.byte_length == 0) != (validity.data == nullptr)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, "bitmask validity");
      }
      return result;
    }
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, "validity encoding");
  }
}

CudaClaimPreflight validate_cuda(cugeo_geometry_cudf_cuda_access const& cuda) {
  require_header(cuda, "CUDA access");
  require_reserved(cuda.reserved, std::size(cuda.reserved), "CUDA access");
  if (cuda.device_ordinal < 0 || cuda.cuda_context == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "CUDA context");
  }
  require_identity(cuda.context_identity, "CUDA context identity");
  switch (cuda.producer_kind) {
    case CUGEO_GEOMETRY_CUDF_PRODUCER_READY:
      if (cuda.producer_handle != 0 || cuda.producer_identity.hi != 0 ||
          cuda.producer_identity.lo != 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, "CUDA producer");
      }
      break;
    case CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM:
    case CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT:
      if (cuda.producer_handle == 0 ||
          (cuda.producer_identity.hi == 0 && cuda.producer_identity.lo == 0)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, "CUDA producer");
      }
      if (cuda.producer_kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM &&
          cuda.producer_handle == kLegacyStream) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, "CUDA producer legacy default stream");
      }
      break;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, "CUDA producer kind");
  }
  return {cuda.device_ordinal,
          cuda.producer_kind,
          cuda.cuda_context,
          cuda.producer_handle,
          cuda.context_identity,
          cuda.producer_identity};
}

void add_total(std::uint64_t& total, std::uint64_t amount,
               char const* subject) {
  if (!checked_add(total, amount, total)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, subject);
  }
}

ColumnPreflight validate_column(cugeo_geometry_cudf_column_desc const& column,
                                std::uint64_t table_rows,
                                TablePreflight& result) {
  require_header(column, "column");
  require_reserved(column.reserved, std::size(column.reserved), "column");
  auto name = copy_text(column.field_name, false, result, "field name");
  if (column.nullable > 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, "column nullability");
  }
  validate_logical_type_contract(
      column.logical_type, column.decimal_precision, column.decimal_scale,
      column.time_unit, column.timestamp_adjusted_to_utc, column.type_digest,
      column.nullable, "column logical type");
  if (column.row_count != table_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "column row count");
  }
  std::uint64_t expected{};
  std::uint64_t offsets_bytes{};
  if (offsets_layout_type(column.logical_type)) {
    if (column.layout != ordinary_layout(column.logical_type)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "text column layout");
    }
    require_pointer_length(column.values, column.values_bytes, 0,
                           "text fixed-width values");
    if (column.text_offset_width != sizeof(std::int32_t) &&
        column.text_offset_width != sizeof(std::int64_t)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "text offset width");
    }
    if (reinterpret_cast<std::uintptr_t>(column.text_offsets) %
            column.text_offset_width != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "text offsets alignment");
    }
    std::uint64_t offsets_count{};
    if (!checked_add(column.row_count, std::uint64_t{1}, offsets_count) ||
        !checked_mul(offsets_count, std::uint64_t{column.text_offset_width},
                     offsets_bytes)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "text offsets extent");
    }
    require_pointer_length(column.text_offsets, column.text_offsets_bytes,
                           offsets_bytes, "text offsets");
    if (column.text_offset_width == sizeof(std::int32_t) &&
        column.text_chars_bytes >
            static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "text chars extent");
    }
    require_pointer_length(column.text_chars, column.text_chars_bytes,
                           column.text_chars_bytes, "text chars");
    if (!checked_add(offsets_bytes, column.text_chars_bytes, expected)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "text value extent");
    }
  } else {
    if (column.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "fixed-width column layout");
    }
    if (column.text_offset_width != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "fixed-width text offset width");
    }
    expected = fixed_width_extent(column.logical_type, column.decimal_precision,
                                  column.row_count);
    require_pointer_length(column.values, column.values_bytes, expected,
                           "column values");
    require_pointer_length(column.text_offsets, column.text_offsets_bytes, 0,
                           "fixed-width text offsets");
    require_pointer_length(column.text_chars, column.text_chars_bytes, 0,
                           "fixed-width text chars");
  }
  auto validity = validate_validity(column.validity, column.row_count,
                                    column.nullable == 1);
  require_identity(column.column_version, "column version");
  require_identity(column.column_owner, "column owner");

  bool has_cuda = false;
  CudaClaimPreflight cuda{};
  switch (column.residency) {
    case CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST:
      if (column.cuda != nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, "host column CUDA access");
      }
      break;
    case CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA:
      if (column.storage_owner == nullptr || column.cuda == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, "CUDA column owner/access");
      }
      cuda = validate_cuda(*column.cuda);
      has_cuda = true;
      break;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, "column residency");
  }

  add_total(result.total_value_bytes, expected, "table value byte total");
  add_total(result.total_required_validity_bytes, validity.required_bytes,
            "table validity byte total");
  return {column.field_id,
          column.logical_type,
          column.decimal_precision,
          column.decimal_scale,
          column.time_unit,
          column.timestamp_adjusted_to_utc,
          column.type_digest,
          column.nullable == 1,
          column.residency,
          column.layout,
          name,
          column.row_count,
          column.values_bytes,
          reinterpret_cast<std::uintptr_t>(column.values),
          column.text_offset_width,
          column.text_offsets_bytes,
          reinterpret_cast<std::uintptr_t>(column.text_offsets),
          column.text_chars_bytes,
          reinterpret_cast<std::uintptr_t>(column.text_chars),
          validity,
          column.column_version,
          column.column_owner,
          reinterpret_cast<std::uintptr_t>(column.storage_owner),
          has_cuda,
          cuda};
}

TablePreflight validate_base(cugeo_geometry_cudf_table_desc const& descriptor,
                             std::pmr::memory_resource* resource) {
  require_header(descriptor, "table");
  require_reserved(descriptor.reserved, std::size(descriptor.reserved), "table");
  if (descriptor.row_count > kMaximumRows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "table row count");
  }
  if (descriptor.column_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "table column count");
  }
  std::uint64_t descriptor_bytes{};
  if (!checked_mul(descriptor.column_count,
                   static_cast<std::uint64_t>(sizeof(cugeo_geometry_cudf_column_desc)),
                   descriptor_bytes)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "column descriptor extent");
  }
  (void)descriptor_bytes;

  TablePreflight result(resource);
  result.row_count = descriptor.row_count;
  result.input_id = copy_text(descriptor.input_id, true, result, "input id");
  result.row_domain_name =
      copy_text(descriptor.row_domain_name, true, result, "row domain name");
  require_identity(descriptor.table_version, "table version");
  require_identity(descriptor.table_owner, "table owner");
  require_identity(descriptor.row_domain_version, "row domain version");
  require_identity(descriptor.row_domain_owner, "row domain owner");
  result.table_version = descriptor.table_version;
  result.table_owner = descriptor.table_owner;
  result.row_domain_version = descriptor.row_domain_version;
  result.row_domain_owner = descriptor.row_domain_owner;

  auto columns = records(descriptor.columns, descriptor.column_count,
                         "table columns");
  result.columns.reserve(columns.size());
  result.field_index.reserve(columns.size());
  for (auto const& column : columns) {
    auto validated = validate_column(column, descriptor.row_count, result);
    auto const ordinal = result.columns.size();
    if (!result.field_index.emplace(validated.field_id,
                                    TableFieldIndexEntry{false, ordinal})
             .second) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "field id");
    }
    result.columns.push_back(validated);
  }
  return result;
}

bool text_equal(TablePreflight const& table, TableTextIndex left,
                TableTextIndex right) noexcept {
  return left.size == right.size &&
         std::equal(table.text.begin() + left.offset,
                    table.text.begin() + left.offset + left.size,
                    table.text.begin() + right.offset);
}

// Whether `column` may share `geometry`'s field id as its WKB source.
bool wkb_source_of(ColumnPreflight const& column,
                   cugeo_geometry_cudf_provider_geometry_sidecar_desc const& geometry,
                   TableTextIndex geometry_name, TablePreflight const& table) {
  return column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
         column.nullable == (geometry.nullable == 1) &&
         text_equal(table, column.field_name, geometry_name);
}

}

TablePreflight validate_table_preflight(cugeo_geometry_cudf_table_desc const& descriptor,
                                        std::pmr::memory_resource* resource) {
  if (resource == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table memory resource");
  }
  return validate_base(descriptor, resource);
}

TablePreflight validate_provider_spatial_table_preflight(
    cugeo_geometry_cudf_provider_spatial_table_desc const& descriptor,
    std::pmr::memory_resource* resource) {
  if (resource == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table memory resource");
  }
  require_header(descriptor, "provider spatial table");
  require_reserved(descriptor.reserved, std::size(descriptor.reserved),
                   "provider spatial table");
  if (descriptor.table == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                      "provider spatial table base table");
  }
  if (descriptor.geometry_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "provider geometry descriptor extent");
  }
  if (descriptor.geometry_count == 0 && descriptor.wkb_declaration_count == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                      "provider spatial table geometry array");
  }
  auto geometries = records(descriptor.geometries, descriptor.geometry_count,
                            "provider geometry sidecars");
  auto result = validate_base(*descriptor.table, resource);
  if (descriptor.wkb_declaration_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "WKB declaration extent");
  }
  if (reinterpret_cast<std::uintptr_t>(descriptor.wkb_declarations) %
          alignof(cugeo_geometry_cudf_provider_wkb_declaration_desc) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "WKB declaration alignment");
  }
  auto declarations = records(descriptor.wkb_declarations,
                             descriptor.wkb_declaration_count, "WKB declarations");
  for (auto const& declaration : declarations) {
    require_header(declaration, "WKB declaration");
    require_reserved(declaration.reserved, std::size(declaration.reserved),
                     "WKB declaration");
    auto field = result.field_index.find(declaration.field_id);
    if (field == result.field_index.end() || field->second.geometry ||
        result.columns[field->second.ordinal].logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY ||
        declaration.declared_family_mask == 0 ||
        (declaration.declared_family_mask & ~kKnownGeometryFamilies) != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "WKB declaration field contract");
    }
    auto& column = result.columns[field->second.ordinal];
    if (column.wkb_declared_family_mask != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "WKB declaration field");
    }
    column.wkb_declared_family_mask = declaration.declared_family_mask;
  }
  result.geometries.reserve(geometries.size());
  result.field_index.reserve(result.field_index.size() + geometries.size());
  for (auto const& geometry : geometries) {
    require_header(geometry, "provider geometry sidecar");
    require_reserved(geometry.reserved, std::size(geometry.reserved),
                     "provider geometry sidecar");
    auto field_name = copy_text(geometry.field_name, false, result,
                                "geometry field name");
    if (geometry.nullable > 1) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
                        "geometry nullability");
    }
    if ((geometry.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
         geometry.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) ||
        geometry.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR ||
        geometry.provider_object_kind != CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY ||
        geometry.provider_object_version == 0 || geometry.family_mask == 0 ||
        (geometry.family_mask & ~kKnownGeometryFamilies) != 0 ||
        geometry_axes_mask(geometry.axes) == 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "provider geometry field contract");
    }
    require_digest(geometry.type_digest, "geometry type digest");
    if (geometry.row_count != result.row_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                        "provider geometry row count");
    }
    if (geometry.provider_object == nullptr || geometry.storage_owner == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "provider geometry ownership");
    }
    require_digest(geometry.provider_identity, "geometry provider identity");
    require_digest(geometry.qualification_identity,
                   "geometry qualification identity");
    require_identity(geometry.geometry_version, "geometry version");
    require_identity(geometry.geometry_owner, "geometry owner");
    require_identity(geometry.row_domain_version,
                     "geometry row domain version");
    require_identity(geometry.row_domain_owner, "geometry row domain owner");
    if (geometry.row_domain_version.hi != result.row_domain_version.hi ||
        geometry.row_domain_version.lo != result.row_domain_version.lo ||
        geometry.row_domain_owner.hi != result.row_domain_owner.hi ||
        geometry.row_domain_owner.lo != result.row_domain_owner.lo) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_STALE_DATA, "geometry row domain");
    }
    if (geometry.cuda == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
                        "provider geometry CUDA access");
    }
    auto cuda = validate_cuda(*geometry.cuda);
    if (geometry.rejection_encoding > CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "provider geometry rejection encoding");
    }
    auto const rejected = geometry.rejected != nullptr;
    require_pointer_length(geometry.rejected, geometry.rejected_bytes,
                           rejected ? result.row_count : 0,
                           "provider geometry rejection mask");
    if (rejected != (geometry.rejection_status != CUGEO_GEOMETRY_CUDF_SUCCESS)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "provider geometry rejection status");
    }
    auto rejection_message = copy_text(geometry.rejection_message, rejected, result,
                                       "provider geometry rejection message");
    if (!rejected && rejection_message.size != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "provider geometry rejection message");
    }
    auto const ordinal = result.geometries.size();
    auto [entry, inserted] = result.field_index.emplace(
        geometry.field_id, TableFieldIndexEntry{true, ordinal});
    if (!inserted) {
      if (entry->second.geometry ||
          !wkb_source_of(result.columns[entry->second.ordinal], geometry,
                         field_name, result)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD,
                          "provider geometry field");
      }
      entry->second = {true, ordinal, entry->second.ordinal};
    }
    result.geometries.push_back(
        {geometry.field_id,
         geometry.logical_type,
         geometry.nullable == 1,
         geometry.layout,
         field_name,
         geometry.type_digest,
         geometry.family_mask,
         geometry.axes,
         geometry.srid,
         geometry.row_count,
         reinterpret_cast<std::uintptr_t>(geometry.provider_object),
         geometry.provider_object_kind,
         geometry.provider_object_version,
         geometry.provider_identity,
         geometry.qualification_identity,
         geometry.geometry_version,
         geometry.geometry_owner,
         geometry.row_domain_version,
         geometry.row_domain_owner,
         reinterpret_cast<std::uintptr_t>(geometry.storage_owner),
         cuda,
         reinterpret_cast<std::uintptr_t>(geometry.rejected),
         geometry.rejected_bytes,
         geometry.rejection_status,
         geometry.rejection_encoding,
         rejection_message});
  }
  return result;
}

}
