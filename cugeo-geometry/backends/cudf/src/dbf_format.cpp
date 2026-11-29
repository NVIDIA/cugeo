// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "dbf_format.hpp"

#include "api_boundary.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <unordered_set>

namespace cugeo::geometry::cudf::detail::dbf {
namespace {

std::uint32_t le16(std::uint8_t const* p) noexcept {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8);
}
std::uint32_t le32(std::uint8_t const* p) noexcept {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
         (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}
std::uint32_t be32(std::uint8_t const* p) noexcept {
  return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
         (std::uint32_t(p[2]) << 8) | std::uint32_t(p[3]);
}

std::string lower_ascii(std::string_view text) {
  std::string result{text};
  for (auto& c : result)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return result;
}

void append_utf8(std::string& out, std::uint32_t scalar) {
  if (scalar < 0x80) {
    out.push_back(static_cast<char>(scalar));
  } else if (scalar < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (scalar >> 6)));
    out.push_back(static_cast<char>(0x80 | (scalar & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xE0 | (scalar >> 12)));
    out.push_back(static_cast<char>(0x80 | ((scalar >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (scalar & 0x3F)));
  }
}

bool valid_utf8(std::string_view text) noexcept {
  std::size_t i = 0;
  while (i < text.size()) {
    auto const b = static_cast<std::uint8_t>(text[i]);
    std::size_t n = 0;
    std::uint32_t min = 0, scalar = 0;
    if (b < 0x80) { ++i; continue; }
    if (b >= 0xC2 && b < 0xE0) { n = 1; min = 0x80; scalar = b & 0x1F; }
    else if (b >= 0xE0 && b < 0xF0) { n = 2; min = 0x800; scalar = b & 0x0F; }
    else if (b >= 0xF0 && b < 0xF5) { n = 3; min = 0x10000; scalar = b & 0x07; }
    else return false;
    if (i + n >= text.size()) return false;
    for (std::size_t k = 1; k <= n; ++k) {
      auto const c = static_cast<std::uint8_t>(text[i + k]);
      if ((c & 0xC0) != 0x80) return false;
      scalar = (scalar << 6) | (c & 0x3F);
    }
    if (scalar < min || scalar > 0x10FFFF ||
        (scalar >= 0xD800 && scalar <= 0xDFFF))
      return false;
    i += n + 1;
  }
  return true;
}

// Classifies one field descriptor into its column kind.
void classify(Field& field) {
  switch (field.type) {
    case 'N': {
      if (field.decimals == 0 && field.width <= 9) {
        field.kind = FieldKind::Int32;
      } else if (field.decimals == 0 && field.width <= 18) {
        field.kind = FieldKind::Int64;
      } else {
        auto const precision = static_cast<std::int32_t>(
            field.width - (field.decimals != 0 ? 1u : 0u));
        auto const scale = static_cast<std::int32_t>(field.decimals);
        if (precision < 1 || precision > 38 || scale > precision) {
          field.kind = FieldKind::Opaque;
          return;
        }
        field.precision = precision;
        field.scale = scale;
        field.kind = precision <= 18 ? FieldKind::Decimal64 : FieldKind::Decimal128;
      }
      return;
    }
    case 'F': field.kind = FieldKind::Float64; return;
    case 'D':
      field.kind = field.width == 8 ? FieldKind::Date : FieldKind::Opaque;
      return;
    case 'L':
      field.kind = field.width == 1 ? FieldKind::Logical : FieldKind::Opaque;
      return;
    case 'C': field.kind = FieldKind::Text; return;
    default: field.kind = FieldKind::Opaque; return;
  }
}

}

Prefix parse_prefix(std::span<std::uint8_t const> bytes) {
  if (bytes.size() < kHeaderPrefixBytes)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".dbf is shorter than its 32-byte header");
  Prefix prefix;
  prefix.version = bytes[0];
  // dBASE III tables (0x03, with memo 0x83, dBASE IV 0x8B...) share the low
  // version bits 011. Visual FoxPro (0x30-0x32) and dBASE 7 (0x04) carry
  // other field types and header extensions.
  if ((prefix.version & 0x07) != 0x03)
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                      "unsupported .dbf version (only dBASE III tables are read)");
  prefix.records = le32(bytes.data() + 4);
  prefix.header_bytes = le16(bytes.data() + 8);
  prefix.record_bytes = le16(bytes.data() + 10);
  prefix.language_driver = bytes[29];
  if (prefix.header_bytes < kHeaderPrefixBytes + 1 || prefix.record_bytes < 1)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "invalid .dbf header or record length");
  return prefix;
}

Header parse_header(std::span<std::uint8_t const> bytes,
                    std::uint64_t file_bytes, std::uint32_t codepage) {
  auto const prefix = parse_prefix(bytes);
  if (bytes.size() < prefix.header_bytes)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".dbf header is truncated");
  Header header;
  header.version = prefix.version;
  header.language_driver = prefix.language_driver;
  header.records = prefix.records;
  header.header_bytes = prefix.header_bytes;
  header.record_bytes = prefix.record_bytes;
  // Descriptors first; widths are resolved once the whole set is known.
  struct Raw final {
    Field field;
    std::uint32_t low{};
    std::uint32_t high{};
  };
  std::vector<Raw> raw;
  std::uint64_t position = kHeaderPrefixBytes;
  bool terminated = false;
  while (position < prefix.header_bytes) {
    if (bytes[position] == 0x0D) {
      terminated = true;
      break;
    }
    if (position + kFieldDescriptorBytes > prefix.header_bytes)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".dbf field descriptor is truncated");
    auto const* d = bytes.data() + position;
    std::size_t name_bytes = 0;
    while (name_bytes < 11 && d[name_bytes] != 0) ++name_bytes;
    Raw entry;
    entry.field.name = transcode(
        std::string_view{reinterpret_cast<char const*>(d), name_bytes}, codepage);
    // Names are stored space-padded by some writers.
    while (!entry.field.name.empty() && entry.field.name.back() == ' ')
      entry.field.name.pop_back();
    if (entry.field.name.empty())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".dbf field has an empty name");
    entry.field.type = static_cast<char>(d[11]);
    entry.low = d[16];
    entry.high = d[17];
    raw.push_back(std::move(entry));
    position += kFieldDescriptorBytes;
  }
  if (!terminated)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".dbf field descriptors are not terminated");
  // A character field's decimal-count byte is either formatting noise
  // (shapelib ignores it) or, in Clipper/FoxPro tables, the high byte of a
  // width above 255. The record length decides: the plain reading wins when
  // it matches, else the wide one must.
  auto const total = [&](bool wide) {
    std::uint64_t sum = 1;
    for (auto const& entry : raw)
      sum += entry.low + (wide && entry.field.type == 'C' ? 256u * entry.high : 0u);
    return sum;
  };
  bool wide = false;
  if (total(false) != prefix.record_bytes) {
    if (total(true) != prefix.record_bytes)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        ".dbf record length differs from the sum of field widths");
    wide = true;
  }
  std::uint64_t offset = 0;
  std::unordered_set<std::string> names;
  for (auto& entry : raw) {
    auto& field = entry.field;
    if (field.type == 'C') {
      field.width = entry.low + (wide ? 256u * entry.high : 0u);
      field.decimals = 0;
    } else {
      field.width = entry.low;
      field.decimals = entry.high;
    }
    if (field.width == 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".dbf field has zero width");
    field.offset = static_cast<std::uint32_t>(offset);
    offset += field.width;
    classify(field);
    auto const key = lower_ascii(field.name);
    if (key == "geometry")
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        ".dbf field name 'geometry' collides with the Shapefile "
                        "geometry column");
    if (!names.insert(key).second)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "duplicate .dbf field name");
    header.fields.push_back(std::move(field));
  }
  if (prefix.records != 0 &&
      (file_bytes < prefix.header_bytes ||
       (file_bytes - prefix.header_bytes) / prefix.record_bytes < prefix.records))
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".dbf record area is truncated");
  return header;
}

std::string trim_cpg(std::string_view cpg) {
  auto const space = [](char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\0';
  };
  while (!cpg.empty() && space(cpg.front())) cpg.remove_prefix(1);
  while (!cpg.empty() && space(cpg.back())) cpg.remove_suffix(1);
  return std::string{cpg};
}

std::uint32_t resolve_codepage(std::optional<std::string_view> cpg,
                               std::uint8_t language_driver) {
  if (cpg.has_value()) {
    std::string key;
    for (auto c : trim_cpg(*cpg)) {
      if (c == ' ' || c == '-' || c == '_') continue;
      key.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    if (key == "UTF8" || key == "65001") return CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8;
    if (key == "ISO88591" || key == "LATIN1" || key == "88591" ||
        key == "28591" || key == "ISO885911987")
      return CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1;
    if (key == "CP1252" || key == "1252" || key == "WINDOWS1252" ||
        key == "ANSI1252")
      return CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252;
    return CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED;
  }
  switch (language_driver) {
    case 0x00: return CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_ASCII;
    case 0x03: return CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252;
    case 0x57: return CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1;
    default: return CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED;
  }
}

std::string transcode(std::string_view bytes, std::uint32_t codepage) {
  auto const ascii = std::all_of(bytes.begin(), bytes.end(), [](char c) {
    return static_cast<std::uint8_t>(c) < 0x80;
  });
  if (ascii) return std::string{bytes};
  switch (codepage) {
    case CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8:
      if (!valid_utf8(bytes))
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "invalid UTF-8 in a .dbf field name");
      return std::string{bytes};
    case CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1:
    case CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252: {
      std::string out;
      for (auto c : bytes) {
        auto const byte = static_cast<std::uint8_t>(c);
        auto const scalar = codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252
                                ? cp1252_scalar(byte) : byte;
        if (scalar == 0 && byte != 0)
          throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                            "undefined CP1252 byte in a .dbf field name");
        append_utf8(out, scalar);
      }
      return out;
    }
    case CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_ASCII:
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "non-ASCII .dbf field name without a declared codepage");
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "non-ASCII .dbf field name under an unsupported codepage");
  }
}

ShapeHeader parse_shape_header(std::span<std::uint8_t const> bytes) {
  if (bytes.size() < 100)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".shp is shorter than its 100-byte header");
  if (be32(bytes.data()) != 9994 || le32(bytes.data() + 28) != 1000)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".shp file code or version is invalid");
  ShapeHeader header;
  header.shape_type = le32(bytes.data() + 32);
  switch (header.shape_type) {
    case 0: case 1: case 3: case 5: case 8: case 11: case 13: case 15:
    case 18: case 21: case 23: case 25: case 28: case 31: break;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".shp shape type is unknown");
  }
  header.file_bytes = std::uint64_t{be32(bytes.data() + 24)} * 2;
  return header;
}

std::uint32_t shape_family_mask(std::uint32_t shape_type) noexcept {
  if (shape_type == 31) return 0;  // MultiPatch
  switch (shape_type % 10) {
    case 1: return CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    case 3: return CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING;
    case 5: return CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
    case 8: return CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT;
    default: return 0;  // Null and MultiPatch
  }
}

std::uint32_t shape_axes(std::uint32_t shape_type) noexcept {
  if (shape_type == 0 || shape_type == 31) return CUGEO_GEOMETRY_CUDF_AXES_XY;
  if (shape_type > 20) return CUGEO_GEOMETRY_CUDF_AXES_XYM;
  if (shape_type > 10) return CUGEO_GEOMETRY_CUDF_AXES_XYZM;
  return CUGEO_GEOMETRY_CUDF_AXES_XY;
}

std::vector<std::string> sibling_paths(std::string_view shp,
                                       std::string_view extension) {
  if (shp.size() < 4 || lower_ascii(shp.substr(shp.size() - 4)) != ".shp")
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "Shapefile source path must name a .shp file");
  auto const stem = std::string{shp.substr(0, shp.size() - 4)};
  auto const upper = std::isupper(static_cast<unsigned char>(shp.back())) != 0;
  std::string lower{extension}, caps;
  for (auto c : lower)
    caps.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
  if (upper) return {stem + caps, stem + lower};
  return {stem + lower, stem + caps};
}

}
