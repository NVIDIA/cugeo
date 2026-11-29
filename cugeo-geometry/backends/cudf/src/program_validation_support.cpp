// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "program_records.hpp"
#include "program_validation_support.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "date_trunc.hpp"
#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "read_binding_validation.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <memory_resource>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <vector>

namespace cugeo::geometry::cudf::detail::program_validation {

void require_reserved(std::uint64_t const* values, std::size_t count, char const* subject) {
  if (!reserved_zero(values, count)) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, subject);
}

void require_digest(cugeo_geometry_cudf_digest256 const& digest, char const* subject) {
  if (!digest_nonzero(digest)) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, subject);
}

void add_text(std::size_t& total, cugeo_geometry_cudf_bytes bytes, std::uint64_t individual_limit,
              char const* subject) {
  require_bytes(bytes, individual_limit, false, subject);
  std::size_t amount{};
  if (!to_size(bytes.size, amount) || !checked_add(total, amount, total) ||
      total > CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "program text ceiling");
  }
}

bool enum_between(std::uint32_t value, std::uint32_t first, std::uint32_t last) noexcept {
  return value >= first && value <= last;
}

bool args_zero(cugeo_geometry_cudf_semantic_record const& record, std::size_t first) noexcept {
  for (std::size_t i = first; i < CUGEO_GEOMETRY_CUDF_SEMANTIC_ARGUMENTS; ++i) {
    if (record.arguments[i] != 0) return false;
  }
  return true;
}

cugeo_geometry_cudf_digest256 digest_from_words_le(std::uint64_t const* words) noexcept {
  cugeo_geometry_cudf_digest256 result{};
  for (std::size_t word = 0; word < 4; ++word) {
    for (unsigned byte = 0; byte < 8; ++byte) {
      result.bytes[word * 8 + byte] =
          static_cast<std::uint8_t>(words[word] >> (byte * 8u));
    }
  }
  return result;
}

void hash_u64_le(Sha256& hash, std::uint64_t value) noexcept {
  std::array<std::uint8_t, 8> bytes{};
  for (unsigned byte = 0; byte < bytes.size(); ++byte) {
    bytes[byte] = static_cast<std::uint8_t>(value >> (byte * 8u));
  }
  hash.update(bytes.data(), bytes.size());
}

cugeo_geometry_cudf_digest256 read_source_contract_digest(std::uint64_t shape,
                                             cugeo_geometry_cudf_bytes input,
                                             cugeo_geometry_cudf_bytes row_domain) noexcept {
  Sha256 hash;
  constexpr char domain[] = "spatial-execution/read-source-contract";
  hash.update(domain, sizeof(domain));
  hash_u64_le(hash, shape);
  hash_u64_le(hash, input.size);
  if (input.size != 0) hash.update(input.data, static_cast<std::size_t>(input.size));
  hash_u64_le(hash, row_domain.size);
  if (row_domain.size != 0) {
    hash.update(row_domain.data, static_cast<std::size_t>(row_domain.size));
  }
  return hash.finish();
}

bool bytes_equal(cugeo_geometry_cudf_bytes bytes, char const* literal) noexcept {
  std::size_t length = 0;
  while (literal[length] != '\0') ++length;
  return bytes.size == length &&
         (length == 0 || std::equal(bytes.data, bytes.data + length,
                                    reinterpret_cast<std::uint8_t const*>(literal)));
}

bool bytes_empty(cugeo_geometry_cudf_bytes bytes) noexcept { return bytes.size == 0; }

bool bytes_equal(cugeo_geometry_cudf_bytes left, cugeo_geometry_cudf_bytes right) noexcept {
  return left.size == right.size &&
         (left.size == 0 ||
          std::equal(left.data, left.data + static_cast<std::size_t>(left.size), right.data));
}

bool bytes_equal(cugeo_geometry_cudf_bytes bytes, cugeo_geometry_cudf_digest256 const& digest) noexcept {
  constexpr char digits[] = "0123456789abcdef";
  if (bytes.size != 64 || bytes.data == nullptr) return false;
  for (std::size_t i = 0; i < 32; ++i) {
    auto const byte = digest.bytes[i];
    if (bytes.data[i * 2] != static_cast<std::uint8_t>(digits[byte >> 4u]) ||
        bytes.data[i * 2 + 1] != static_cast<std::uint8_t>(digits[byte & 0x0fu])) {
      return false;
    }
  }
  return true;
}

bool lower_hex_digest(cugeo_geometry_cudf_bytes bytes) noexcept {
  return bytes.size == 64 && bytes.data != nullptr &&
         std::all_of(bytes.data, bytes.data + 64, [](std::uint8_t byte) {
           return (byte >= '0' && byte <= '9') || (byte >= 'a' && byte <= 'f');
         });
}

cugeo_geometry_cudf_digest256 digest_from_lower_hex(cugeo_geometry_cudf_bytes bytes) noexcept {
  cugeo_geometry_cudf_digest256 result{};
  if (lower_hex_digest(bytes)) {
    auto nibble = [](std::uint8_t byte) {
      return static_cast<std::uint8_t>(byte <= '9' ? byte - '0' : byte - 'a' + 10);
    };
    for (std::size_t i = 0; i < 32; ++i) {
      result.bytes[i] = static_cast<std::uint8_t>(nibble(bytes.data[i * 2]) << 4u |
                                                  nibble(bytes.data[i * 2 + 1]));
    }
  }
  return result;
}

bool ordinate_argument_is_planar_point(std::span<cugeo_geometry_cudf_semantic_record const> records) {
  return records.size() > 1 && (records[0].arguments[7] >> 32u) >= 1 &&
         lower_hex_digest(records[1].text0) &&
         (records[1].geometry_family_mask & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) != 0 &&
         canonical_geometry_record_valid(
             records[1], digest_from_lower_hex(records[1].text0));
}

bool logical_type_metadata_syntax_valid(
    std::uint32_t logical_type, std::int32_t decimal_precision,
    std::int32_t decimal_scale, std::uint32_t time_unit,
    std::uint32_t timestamp_adjusted_to_utc, std::uint32_t nullable,
    bool allow_empty = false) noexcept {
  bool const no_decimal = decimal_precision == 0 && decimal_scale == 0;
  bool const no_time = time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE &&
                       timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
  if (logical_type == 0) {
    return allow_empty && nullable == 0 && no_decimal && no_time;
  }
  if (nullable > 1) return false;
  bool syntax_valid = false;
  switch (logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: case CUGEO_GEOMETRY_CUDF_TYPE_INT32: case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: case CUGEO_GEOMETRY_CUDF_TYPE_TEXT: case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY: case CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE: case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
      syntax_valid = no_decimal && no_time;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      syntax_valid = decimal_precision >= 1 && decimal_precision <= 38 &&
                     decimal_scale >= 0 && decimal_scale <= decimal_precision &&
                     no_time;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      syntax_valid = no_decimal &&
                     (time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
                      time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) &&
                     timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      syntax_valid = no_decimal &&
                     (time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ||
                      time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND) &&
                     timestamp_adjusted_to_utc ==
                         CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
      break;
    default: return false;
  }
  return syntax_valid;
}

void validate_logical_type_metadata(
    std::uint32_t logical_type, std::int32_t decimal_precision,
    std::int32_t decimal_scale, std::uint32_t time_unit,
    std::uint32_t timestamp_adjusted_to_utc,
    cugeo_geometry_cudf_digest256 const& type_digest, std::uint32_t nullable,
    bool allow_empty, char const* subject) {
  if (logical_type == 0) {
    if (!logical_type_metadata_syntax_valid(
            logical_type, decimal_precision, decimal_scale, time_unit,
            timestamp_adjusted_to_utc, nullable, allow_empty) ||
        digest_nonzero(type_digest)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, subject);
    }
    return;
  }
  if (!digest_nonzero(type_digest)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, subject);
  }
  if (!logical_type_metadata_syntax_valid(
          logical_type, decimal_precision, decimal_scale, time_unit,
          timestamp_adjusted_to_utc, nullable, allow_empty)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, subject);
  }
  if (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
      logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY ||
      logical_type == CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE) {
    return;
  }
  if (!canonical_value_type_digest_equal(
          logical_type, decimal_precision, decimal_scale, time_unit,
          timestamp_adjusted_to_utc, nullable, type_digest)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, subject);
  }
}

bool logical_type_layout_valid(std::uint32_t logical_type,
                               std::uint32_t layout) noexcept {
  if (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT || logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
    return layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  }
  if (layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB || layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW ||
      layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB) {
    return spatial_logical_type(logical_type);
  }
  return enum_between(layout, CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL, CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT);
}

bool value_contract_equal(cugeo_geometry_cudf_semantic_record const& left,
                          cugeo_geometry_cudf_semantic_record const& right) noexcept {
  return std::equal(left.arguments + 1, left.arguments + CUGEO_GEOMETRY_CUDF_SEMANTIC_ARGUMENTS,
                    right.arguments + 1) && bytes_equal(left.text0, right.text0) &&
         left.geometry_family_mask == right.geometry_family_mask &&
         left.geometry_srid == right.geometry_srid && left.geometry_flags == right.geometry_flags;
}

bool operation_value_contract_equal(cugeo_geometry_cudf_program_operation const& operation,
                                    cugeo_geometry_cudf_semantic_record const& value) noexcept {
  return value.arguments[1] == operation.logical_type &&
         value.arguments[2] == operation.nullable &&
         value.arguments[5] == static_cast<std::uint32_t>(operation.decimal_precision) &&
         value.arguments[6] == static_cast<std::uint32_t>(operation.decimal_scale) &&
         value.arguments[7] ==
             (static_cast<std::uint64_t>(operation.timestamp_adjusted_to_utc) << 32u |
              operation.time_unit) &&
         bytes_equal(value.text0, operation.type_digest);
}

struct ByteVectorLess {
  bool operator()(std::pmr::vector<std::uint8_t> const& left,
                  std::pmr::vector<std::uint8_t> const& right) const noexcept {
    auto const common = std::min(left.size(), right.size());
    for (std::size_t index = 0; index < common; ++index) {
      if (left[index] != right[index]) return left[index] < right[index];
    }
    return left.size() < right.size();
  }
};

}
