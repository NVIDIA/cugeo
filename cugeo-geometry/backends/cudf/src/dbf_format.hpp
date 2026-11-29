// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host-side dBASE III (.dbf) header, codepage and Shapefile sibling parsing
// for the Shapefile source. Pure C++: no CUDA or libcudf dependency, so the
// dependency-free build unit-tests it. Every rejection is a StatusError.

#include "cugeo/geometry/cudf/api.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__)
#define CUGEO_GEOMETRY_CUDF_DBF_HOST_DEVICE __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDF_DBF_HOST_DEVICE
#endif

namespace cugeo::geometry::cudf::detail::dbf {

inline constexpr std::uint64_t kHeaderPrefixBytes = 32;
inline constexpr std::uint64_t kFieldDescriptorBytes = 32;

enum class FieldKind : std::uint8_t {
  Int32,
  Int64,
  Decimal64,
  Decimal128,
  Float64,
  Date,
  Logical,
  Text,
  Opaque,
};

struct Field final {
  std::string name;           // UTF-8
  char type{};                // header type byte
  std::uint32_t offset{};     // byte offset in the record, after the flag byte
  std::uint32_t width{};      // bytes
  std::uint32_t decimals{};   // header decimal count (0 for C fields)
  FieldKind kind{FieldKind::Opaque};
  std::int32_t precision{};   // Decimal kinds only
  std::int32_t scale{};       // Decimal kinds only
};

struct Header final {
  std::uint8_t version{};
  std::uint8_t language_driver{};
  std::uint64_t records{};
  std::uint64_t header_bytes{};
  std::uint64_t record_bytes{};
  std::vector<Field> fields;
};

// The fixed 32-byte prefix: version, record count and the header and record
// sizes. Throws CUGEO_GEOMETRY_CUDF_IO_ERROR on a truncated prefix and CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
// on a non-dBASE-III version byte.
struct Prefix final {
  std::uint8_t version{};
  std::uint8_t language_driver{};
  std::uint64_t records{};
  std::uint64_t header_bytes{};
  std::uint64_t record_bytes{};
};
[[nodiscard]] Prefix parse_prefix(std::span<std::uint8_t const> bytes);

// The complete header (prefix plus field descriptors, `prefix.header_bytes`
// bytes). file_bytes is the .dbf size: the record area must fit it. Field
// names are transcoded with `codepage` (see transcode) and must be unique and
// not "geometry" (ASCII-case-insensitively).
[[nodiscard]] Header parse_header(std::span<std::uint8_t const> bytes,
                                  std::uint64_t file_bytes,
                                  std::uint32_t codepage);

// Resolves the text codepage (CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_*) from an optional .cpg
// payload and the language driver byte. The .cpg wins when present.
[[nodiscard]] std::uint32_t resolve_codepage(
    std::optional<std::string_view> cpg, std::uint8_t language_driver);

// The .cpg payload with surrounding whitespace removed.
[[nodiscard]] std::string trim_cpg(std::string_view cpg);

// Transcodes host bytes to UTF-8 (field names). Throws CUGEO_GEOMETRY_CUDF_IO_ERROR on bytes
// the codepage cannot represent and CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE on non-ASCII bytes
// under an UNSUPPORTED codepage.
[[nodiscard]] std::string transcode(std::string_view bytes,
                                    std::uint32_t codepage);

// Unicode scalar of a CP1252 byte, or 0 for the five undefined bytes
// (0x81, 0x8D, 0x8F, 0x90, 0x9D). Bytes below 0x80 and from 0xA0 map to
// themselves.
[[nodiscard]] CUGEO_GEOMETRY_CUDF_DBF_HOST_DEVICE constexpr std::uint32_t cp1252_scalar(std::uint8_t byte) noexcept {
  constexpr std::uint16_t high[32] = {
      0x20AC, 0,      0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
      0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0,      0x017D, 0,
      0,      0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
      0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0,      0x017E, 0x0178};
  return byte >= 0x80 && byte < 0xA0 ? high[byte - 0x80] : byte;
}

// Minimal .shp header facts the source reports (the SDK validates the rest):
// file code 9994, version 1000 and a known shape type.
struct ShapeHeader final {
  std::uint32_t shape_type{};
  std::uint64_t file_bytes{};
};
[[nodiscard]] ShapeHeader parse_shape_header(std::span<std::uint8_t const> bytes);

// Family mask and axes (CUGEO_GEOMETRY_CUDF_FAMILY_* / CUGEO_GEOMETRY_CUDF_AXES_*) implied by a shape
// type. A Null-typed file reports mask 0 and XY.
[[nodiscard]] std::uint32_t shape_family_mask(std::uint32_t shape_type) noexcept;
[[nodiscard]] std::uint32_t shape_axes(std::uint32_t shape_type) noexcept;

// Candidate sibling paths for `extension` (".shx", ".dbf", ".cpg") of a .shp
// path, in lookup order. Throws CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT when `shp` does not end
// in ".shp" (case-insensitively).
[[nodiscard]] std::vector<std::string> sibling_paths(std::string_view shp,
                                                     std::string_view extension);

}
