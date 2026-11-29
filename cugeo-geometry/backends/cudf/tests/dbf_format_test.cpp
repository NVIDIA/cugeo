// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Dependency-free checks of the host .dbf/.shp header parsing behind the
// Shapefile source: field typing, width resolution, codepages
// and typed rejections. Deletion flags are checked on the device
// (live_shapefile_source_test).
#include "api_boundary.hpp"
#include "dbf_format.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace cugeo::geometry::cudf::detail;
using namespace cugeo::geometry::cudf::detail::dbf;

namespace {

struct FieldSpec {
  std::string name;
  char type;
  std::uint8_t width;
  std::uint8_t decimals;
};

std::vector<std::uint8_t> header(std::vector<FieldSpec> const& fields,
                                 std::uint32_t records,
                                 std::uint16_t record_bytes,
                                 std::uint8_t version = 0x03,
                                 std::uint8_t ldid = 0) {
  std::vector<std::uint8_t> out(32, 0);
  auto const header_bytes = static_cast<std::uint16_t>(32 + 32 * fields.size() + 1);
  out[0] = version;
  out[4] = records & 0xFF;
  out[5] = (records >> 8) & 0xFF;
  out[6] = (records >> 16) & 0xFF;
  out[7] = (records >> 24) & 0xFF;
  out[8] = header_bytes & 0xFF;
  out[9] = header_bytes >> 8;
  out[10] = record_bytes & 0xFF;
  out[11] = record_bytes >> 8;
  out[29] = ldid;
  for (auto const& field : fields) {
    std::vector<std::uint8_t> d(32, 0);
    for (std::size_t i = 0; i < field.name.size() && i < 11; ++i)
      d[i] = static_cast<std::uint8_t>(field.name[i]);
    d[11] = static_cast<std::uint8_t>(field.type);
    d[16] = field.width;
    d[17] = field.decimals;
    out.insert(out.end(), d.begin(), d.end());
  }
  out.push_back(0x0D);
  return out;
}

cugeo_geometry_cudf_status status_of(std::function<void()> const& body) {
  try {
    body();
  } catch (StatusError const& error) {
    return error.status();
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void typing() {
  auto const bytes = header({{"I9", 'N', 9, 0},
                             {"I10", 'N', 10, 0},
                             {"I18", 'N', 18, 0},
                             {"W19", 'N', 19, 0},
                             {"W39", 'N', 39, 0},
                             {"D12", 'N', 12, 4},
                             {"D20", 'N', 20, 2},
                             {"F", 'F', 19, 11},
                             {"DAY", 'D', 8, 0},
                             {"OK", 'L', 1, 0},
                             {"T", 'C', 10, 0},
                             {"M", 'M', 10, 0}},
                            0, 1 + 9 + 10 + 18 + 19 + 39 + 12 + 20 + 19 + 8 + 1 + 10 + 10);
  auto const parsed = parse_header(bytes, bytes.size(), CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_ASCII);
  auto const& f = parsed.fields;
  assert(f.size() == 12);
  assert(f[0].kind == FieldKind::Int32 && f[0].offset == 0);
  assert(f[1].kind == FieldKind::Int64 && f[1].offset == 9);
  assert(f[2].kind == FieldKind::Int64);
  assert(f[3].kind == FieldKind::Decimal128 && f[3].precision == 19 && f[3].scale == 0);
  assert(f[4].kind == FieldKind::Opaque);
  assert(f[5].kind == FieldKind::Decimal64 && f[5].precision == 11 && f[5].scale == 4);
  assert(f[6].kind == FieldKind::Decimal128 && f[6].precision == 19 && f[6].scale == 2);
  assert(f[7].kind == FieldKind::Float64);
  assert(f[8].kind == FieldKind::Date);
  assert(f[9].kind == FieldKind::Logical);
  assert(f[10].kind == FieldKind::Text && f[10].width == 10);
  assert(f[11].kind == FieldKind::Opaque);
}

void widths() {
  // 300-byte C field: low byte 44, high byte 1. Only the wide reading adds up.
  auto wide = header({{"LONG", 'C', 44, 1}, {"N", 'N', 4, 0}}, 0, 1 + 300 + 4);
  auto parsed = parse_header(wide, wide.size(), CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8);
  assert(parsed.fields[0].width == 300 && parsed.fields[1].offset == 300);
  // The same bytes with a plain record length: the decimals byte is noise.
  auto plain = header({{"LONG", 'C', 44, 1}, {"N", 'N', 4, 0}}, 0, 1 + 44 + 4);
  parsed = parse_header(plain, plain.size(), CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8);
  assert(parsed.fields[0].width == 44 && parsed.fields[1].offset == 44);
  auto neither = header({{"LONG", 'C', 44, 1}}, 0, 100);
  assert(status_of([&] { (void)parse_header(neither, neither.size(), 1); }) ==
         CUGEO_GEOMETRY_CUDF_IO_ERROR);
}

void rejections() {
  auto const prefix = header({}, 0, 1, 0x30);
  assert(status_of([&] { (void)parse_prefix(prefix); }) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  assert(parse_prefix(header({}, 0, 1, 0x83)).version == 0x83);
  std::vector<std::uint8_t> shortened(10, 3);
  assert(status_of([&] { (void)parse_prefix(shortened); }) == CUGEO_GEOMETRY_CUDF_IO_ERROR);
  auto duplicate = header({{"A", 'N', 1, 0}, {"a", 'N', 1, 0}}, 0, 3);
  assert(status_of([&] { (void)parse_header(duplicate, duplicate.size(), 1); }) ==
         CUGEO_GEOMETRY_CUDF_IO_ERROR);
  auto geometry = header({{"GEOMETRY", 'C', 1, 0}}, 0, 2);
  assert(status_of([&] { (void)parse_header(geometry, geometry.size(), 1); }) ==
         CUGEO_GEOMETRY_CUDF_IO_ERROR);
  auto truncated = header({{"A", 'N', 4, 0}}, 3, 5);
  assert(status_of([&] {
           (void)parse_header(truncated, truncated.size() + 14, 1);
         }) == CUGEO_GEOMETRY_CUDF_IO_ERROR);
  (void)parse_header(truncated, truncated.size() + 15, 1);
  auto unterminated = header({{"A", 'N', 4, 0}}, 0, 5);
  unterminated.back() = 0x20;
  assert(status_of([&] { (void)parse_header(unterminated, unterminated.size(), 1); }) ==
         CUGEO_GEOMETRY_CUDF_IO_ERROR);
}

void codepages() {
  assert(resolve_codepage(std::string_view{"UTF-8"}, 0x57) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8);
  assert(resolve_codepage(std::string_view{" utf8\r\n"}, 0) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8);
  assert(resolve_codepage(std::string_view{"ISO-8859-1"}, 0) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1);
  assert(resolve_codepage(std::string_view{"latin1"}, 0) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1);
  assert(resolve_codepage(std::string_view{"Windows-1252"}, 0) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252);
  assert(resolve_codepage(std::string_view{"1252"}, 0) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252);
  assert(resolve_codepage(std::string_view{"KOI8-R"}, 0x03) ==
         CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED);
  assert(resolve_codepage(std::nullopt, 0) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_ASCII);
  assert(resolve_codepage(std::nullopt, 0x03) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252);
  assert(resolve_codepage(std::nullopt, 0x57) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1);
  assert(resolve_codepage(std::nullopt, 0x26) == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED);
  assert(trim_cpg(" UTF-8 \r\n") == "UTF-8");

  assert(transcode("abc", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED) == "abc");
  assert(transcode("caf\xE9", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1) == "caf\xC3\xA9");
  assert(transcode("\x80", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252) == "\xE2\x82\xAC");
  assert(transcode("\x80", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1) == "\xC2\x80");
  assert(status_of([] { (void)transcode("\x81", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252); }) ==
         CUGEO_GEOMETRY_CUDF_IO_ERROR);
  assert(status_of([] { (void)transcode("\xC3", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8); }) ==
         CUGEO_GEOMETRY_CUDF_IO_ERROR);
  assert(transcode("\xC3\xA9", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8) == "\xC3\xA9");
  assert(status_of([] { (void)transcode("\xE9", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_ASCII); }) ==
         CUGEO_GEOMETRY_CUDF_IO_ERROR);
  assert(status_of([] { (void)transcode("\xE9", CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED); }) ==
         CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  for (unsigned byte : {0x81u, 0x8Du, 0x8Fu, 0x90u, 0x9Du})
    assert(cp1252_scalar(static_cast<std::uint8_t>(byte)) == 0);
  assert(cp1252_scalar(0x9F) == 0x0178 && cp1252_scalar(0xA0) == 0xA0 &&
         cp1252_scalar('A') == 'A');
}

void shapes() {
  std::vector<std::uint8_t> shp(100, 0);
  shp[2] = 0x27;
  shp[3] = 0x0A;  // 9994
  shp[27] = 50;   // 100 bytes in words
  shp[28] = 0xE8;
  shp[29] = 0x03;  // 1000
  shp[32] = 15;
  auto const parsed = parse_shape_header(shp);
  assert(parsed.shape_type == 15 && parsed.file_bytes == 100);
  shp[32] = 2;
  assert(status_of([&] { (void)parse_shape_header(shp); }) == CUGEO_GEOMETRY_CUDF_IO_ERROR);
  assert(shape_family_mask(5) == (CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON));
  assert(shape_family_mask(13) == (CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING));
  assert(shape_family_mask(28) == CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT);
  assert(shape_family_mask(21) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(shape_family_mask(0) == 0 && shape_family_mask(31) == 0);
  assert(shape_axes(1) == CUGEO_GEOMETRY_CUDF_AXES_XY && shape_axes(11) == CUGEO_GEOMETRY_CUDF_AXES_XYZM &&
         shape_axes(23) == CUGEO_GEOMETRY_CUDF_AXES_XYM && shape_axes(31) == CUGEO_GEOMETRY_CUDF_AXES_XY);

  assert((sibling_paths("/d/a.shp", ".dbf") ==
          std::vector<std::string>{"/d/a.dbf", "/d/a.DBF"}));
  assert((sibling_paths("/d/A.SHP", ".dbf") ==
          std::vector<std::string>{"/d/A.DBF", "/d/A.dbf"}));
  assert(status_of([] { (void)sibling_paths("/d/a.dbf", ".shx"); }) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
}

}

int main() {
  typing();
  widths();
  rejections();
  codepages();
  shapes();
  std::puts("dbf format: ok");
  return 0;
}
