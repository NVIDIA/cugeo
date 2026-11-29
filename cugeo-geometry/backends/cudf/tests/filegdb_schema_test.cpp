// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_format.hpp"
#include "support/expect_status.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>

using namespace cugeo::geometry::cudf::detail;
using cugeo::geometry::cudf::test::expect_status;
namespace {
std::string hex(std::string const& s) {
  constexpr char digits[] = "0123456789abcdef";
  std::string out;
  for (unsigned char c : s) {
    out += digits[c >> 4];
    out += digits[c & 15];
  }
  return out.empty() ? "-" : out;
}
void put(std::vector<std::uint8_t>& b, std::size_t at, std::uint64_t v, unsigned n) {
  for (unsigned i = 0; i < n; ++i)
    b.at(at + i) = static_cast<std::uint8_t>(v >> (8 * i));
}
void value(std::optional<double> v) {
  if (v)
    std::cout << ' ' << *v;
  else
    std::cout << " -";
}
void metadata_controls() {
  auto append = [](auto& b, std::uint64_t v, unsigned width) {
    auto at = b.size();
    b.resize(at + width);
    put(b, at, v, width);
  };
  auto name = [&](auto& b, std::string_view s) {
    append(b, s.size(), 1);
    for (unsigned char c : s)
      append(b, c, 2);
  };
  std::array<double, 3> spatial{2.5, 8.5, 29.0};
  std::array<double, 8> extents{-7.25, -3.5, 10.75, 14.5, -99.0, 120.0, -13.5, 17.25};
  for (unsigned dimensions = 0; dimensions < 4; ++dimensions) {
    for (unsigned grid_flags : {1u, 3u, 5u, 7u}) {
      bool z = dimensions & 1, m = dimensions & 2;
      if ((z && !(grid_flags & 4)) || (m && !(grid_flags & 2)))
        continue;
      std::vector<std::uint8_t> b(14);
      put(b, 4, 4, 4);
      put(b, 8, 0x301u | (z ? 0x80000000u : 0) | (m ? 0x40000000u : 0), 4);
      put(b, 12, 2, 2);
      name(b, "shape");
      name(b, "");
      append(b, 7, 1);
      append(b, 0, 1);
      append(b, 7, 1);
      append(b, 0, 2);
      auto grid_at = b.size();
      append(b, grid_flags, 1);
      auto real = [&](double d) { append(b, std::bit_cast<std::uint64_t>(d), 8); };
      real(-31.5);
      real(-72.25);
      real(1024);
      if (m || (grid_flags & 2)) {
        real(-900);
        real(512);
      }
      if (z || (grid_flags & 4)) {
        real(-800);
        real(256);
      }
      real(0.125);
      if (grid_flags & 2)
        real(0.25);
      if (grid_flags & 4)
        real(0.5);
      std::vector<double> wanted_extent(extents.begin(), extents.begin() + 4);
      if (z)
        wanted_extent.insert(wanted_extent.end(), extents.begin() + 4, extents.begin() + 6);
      if (m)
        wanted_extent.insert(wanted_extent.end(), extents.begin() + 6, extents.end());
      for (auto d : wanted_extent)
        real(d);
      append(b, 0, 1);
      append(b, spatial.size(), 4);
      for (auto d : spatial)
        real(d);
      name(b, "oid");
      name(b, "");
      append(b, 6, 1);
      append(b, 4, 1);
      auto oid_flags = b.size();
      append(b, 2, 1);
      put(b, 0, b.size() - 4, 4);
      filegdb::TableHeader h{0, static_cast<std::uint32_t>(b.size()), 40 + b.size(), 40};
      auto s = filegdb::parse_schema(h, b);
      auto const& g = *s.fields.front().geometry;
      assert(g.extent == wanted_extent);
      assert((g.spatial_grids == std::vector<double>(spatial.begin(), spatial.end())));
      assert(g.grid.m_origin.has_value() == bool(grid_flags & 2));
      assert(g.grid.m_scale.has_value() == bool(grid_flags & 2));
      assert(g.grid.m_tolerance.has_value() == bool(grid_flags & 2));
      assert(g.grid.z_origin.has_value() == bool(grid_flags & 4));
      assert(g.grid.z_scale.has_value() == bool(grid_flags & 4));
      assert(g.grid.z_tolerance.has_value() == bool(grid_flags & 4));
      if (grid_flags & 2)
        assert(*g.grid.m_origin == -900 && *g.grid.m_scale == 512 && *g.grid.m_tolerance == 0.25);
      if (grid_flags & 4)
        assert(*g.grid.z_origin == -800 && *g.grid.z_scale == 256 && *g.grid.z_tolerance == 0.5);
      assert(s.fields[0].required && s.fields[0].editable);
      assert(s.fields[1].required && !s.fields[1].editable && !s.fields[1].nullable);
      auto bad = b;
      bad[grid_at] |= 0x80;
      expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, [&] { filegdb::parse_schema(h, bad); });
      bad = b;
      bad[oid_flags] = 3;
      expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(h, bad); });
      auto smaller = h;
      smaller.maximum_buffer = 1;
      expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(smaller, b); });
    }
  }
  auto scalar = [&](std::string_view field_name, bool editable, unsigned default_bytes) {
    std::vector<std::uint8_t> b(14);
    put(b, 4, 4, 4);
    put(b, 8, 0x100, 4);
    put(b, 12, 2, 2);
    name(b, "oid");
    name(b, "");
    append(b, 6, 1);
    append(b, 4, 1);
    append(b, 2, 1);
    name(b, field_name);
    name(b, "scalar alias");
    append(b, 1, 1);
    append(b, 4, 1);
    append(b, editable ? 4 : 0, 1);
    append(b, default_bytes, 1);
    std::vector<std::uint8_t> value{1, 2, 3, 4};
    b.insert(b.end(), value.begin(), value.begin() + default_bytes);
    put(b, 0, b.size() - 4, 4);
    return b;
  };
  auto valid = scalar("value", true, 4);
  filegdb::TableHeader h{0, 4096, 8192, 40};
  auto parsed = filegdb::parse_schema(h, valid);
  assert(parsed.fields[1].alias == "scalar alias");
  assert((parsed.fields[1].default_value == std::vector<std::uint8_t>{1, 2, 3, 4}));
  auto duplicate = scalar("oid", true, 4);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(h, duplicate); });
  auto noneditable = scalar("value", false, 4);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(h, noneditable); });
  auto width = scalar("value", true, 3);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(h, width); });
  auto missing = valid;
  put(missing, 8, 0x301, 4);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(h, missing); });
  auto extension = valid;
  extension.insert(extension.end(), {1, 2, 3, 4});
  put(extension, 0, extension.size() - 4, 4);
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, [&] { filegdb::parse_schema(h, extension); });
  for (auto bad : {std::vector<std::uint8_t>{0x00, 0xd8}, std::vector<std::uint8_t>{0x00, 0xdc},
                   std::vector<std::uint8_t>{0x00, 0xd8, 0x41, 0x00}})
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::decode_utf16(bad); });
  std::array<std::uint8_t, 4> satellite{0x3d, 0xd8, 0xf0, 0xde};
  assert(filegdb::decode_utf16(satellite) == "\xf0\x9f\x9b\xb0");
}
}
int main(int argc, char** argv) {
  metadata_controls();
  if (argc != 2)
    return 2;
  std::ifstream in(argv[1], std::ios::binary);
  if (!in)
    return 2;
  std::vector<std::uint8_t> b{std::istreambuf_iterator<char>(in), {}};
  auto h = filegdb::parse_table_header(b, b.size());
  auto offset = h.descriptor_offset;
  assert(offset + 4 <= b.size());
  std::uint64_t n{};
  for (unsigned i = 0; i < 4; ++i)
    n |= std::uint64_t{b.at(offset + i)} << (8 * i);
  assert(n <= b.size() - offset - 4);
  auto descriptor = std::vector<std::uint8_t>(b.begin() + offset, b.begin() + offset + 4 + n);
  auto s = filegdb::parse_schema(h, descriptor);
  std::cout << std::setprecision(17);
  std::cout << "S " << unsigned(s.geometry_type()) << ' ' << s.has_z() << ' ' << s.has_m() << ' '
            << s.strings_utf8() << '\n';
  for (auto const& f : s.fields) {
    std::cout << "F " << hex(f.name) << ' ' << unsigned(f.type) << ' ' << f.width << ' '
              << f.nullable << ' ' << f.required << ' ' << f.editable << ' '
              << (f.null_bit ? std::to_string(*f.null_bit) : "-") << '\n';
    if (f.type == filegdb::FieldType::Geometry) {
      auto const& g = *f.geometry;
      auto const& q = g.grid;
      std::cout << "G " << hex(g.crs_wkt) << ' ' << g.crs_known << ' ' << q.x_origin << ' '
                << q.y_origin << ' ' << q.xy_scale << ' ' << q.xy_tolerance;
      value(q.m_origin);
      value(q.m_scale);
      value(q.m_tolerance);
      value(q.z_origin);
      value(q.z_scale);
      value(q.z_tolerance);
      std::cout << '\n';
      std::cout << "E";
      for (auto v : g.extent)
        std::cout << ' ' << v;
      std::cout << "\nI";
      for (auto v : g.spatial_grids)
        std::cout << ' ' << v;
      std::cout << '\n';
    }
  }
  for (std::size_t size = 0; size < descriptor.size(); ++size)
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                  [&] { filegdb::parse_schema(h, std::span(descriptor).first(size)); });
  auto bad = descriptor;
  put(bad, 0, std::numeric_limits<std::uint32_t>::max(), 4);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(h, bad); });
  bad = descriptor;
  put(bad, 12, 65535, 2);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(h, bad); });
  bad = descriptor;
  bad[10] |= 0x80;
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, [&] { filegdb::parse_schema(h, bad); });
  std::size_t first = 14;
  first += 1 + 2 * descriptor.at(first);
  first += 1 + 2 * descriptor.at(first);
  auto type = descriptor.at(first++);
  auto width = first;
  auto flag = first + (type == 4 ? 4 : 1);
  bad = descriptor;
  bad.at(flag) |= 0x80;
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, [&] { filegdb::parse_schema(h, bad); });
  if (type != 4) {
    bad = descriptor;
    bad.at(width) = 255;
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_schema(h, bad); });
  }
  auto header = b;
  put(header, 32, std::numeric_limits<std::uint64_t>::max(), 8);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_table_header(header, b.size()); });
  header = b;
  put(header, 0, 4, 4);
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, [&] { filegdb::parse_table_header(header, b.size()); });
}
