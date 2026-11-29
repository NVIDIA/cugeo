// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_format.hpp"
#include "support/expect_status.hpp"

#include <cassert>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>

using namespace cugeo::geometry::cudf::detail;
using cugeo::geometry::cudf::test::expect_status;
namespace {
std::vector<std::uint8_t> file(char const* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "missing test input");
  return {std::istreambuf_iterator<char>(in), {}};
}
void put(std::vector<std::uint8_t>& b, std::size_t at, std::uint64_t v, unsigned n) {
  for (unsigned i = 0; i < n; ++i)
    b.at(at + i) = static_cast<std::uint8_t>(v >> (8 * i));
}
void widths() {
  for (unsigned width = 4; width <= 6; ++width) {
    std::uint64_t offset = (std::uint64_t{1} << (width * 8 - 1)) + 1234;
    filegdb::Schema schema;
    schema.table = {1, 64, offset + 13, 40};
    schema.descriptor_end = 54;
    std::vector<std::uint8_t> index(16 + width * 1024 + 16);
    put(index, 0, 3, 4);
    put(index, 4, 1, 4);
    put(index, 8, 1, 4);
    put(index, 12, width, 4);
    put(index, 16, offset, width);
    put(index, 16 + width * 1024 + 4, 1, 4);
    put(index, 16 + width * 1024 + 8, 1, 4);
    auto read = [&](std::uint64_t at, std::span<std::uint8_t> out) {
      assert(at == offset && out.size() == 4);
      out[0] = 9;
      out[1] = 0;
      out[2] = 0;
      out[3] = 0;
    };
    auto rows = filegdb::parse_index(schema, index, read);
    assert((rows == std::vector<filegdb::RowSpan>{{1, offset + 4, 9}}));
    auto two = schema;
    two.table.live_rows = 2;
    auto overlap = index;
    put(overlap, 8, 2, 4);
    put(overlap, 16 + width, offset, width);
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_index(two, overlap, read); });
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_index(two, index, read); });
    auto nullable = schema;
    nullable.nullable_fields = 80;
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_index(nullable, index, read); });
    auto metadata = schema;
    metadata.table.descriptor_offset = offset - 1;
    metadata.descriptor_end = offset + 20;
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_index(metadata, index, read); });
    auto excess = index;
    put(excess, 16 + width, offset, width);
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_index(schema, excess, read); });
    auto bad = index;
    put(bad, 16, offset + 1, width);
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] {
      filegdb::parse_index(schema, bad, [](auto, std::span<std::uint8_t> out) {
        std::fill(out.begin(), out.end(), 255);
      });
    });
    bad = index;
    put(bad, 12, 7, 4);
    expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, [&] { filegdb::parse_index(schema, bad, read); });
    bad = index;
    put(bad, 0, 4, 4);
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_index(schema, bad, read); });
    for (std::size_t size = 0; size < index.size(); ++size)
      expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                    [&] { filegdb::parse_index(schema, std::span(index).first(size), read); });
    bad = index;
    put(bad, 4, std::numeric_limits<std::uint32_t>::max(), 4);
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { filegdb::parse_index(schema, bad, read); });
  }
}
}
int main(int argc, char** argv) {
  widths();
  filegdb::Schema empty;
  empty.table = {0, 16, 64, 40};
  empty.descriptor_end = 54;
  std::vector<std::uint8_t> sparse(32 + 262144);
  put(sparse, 0, 3, 4);
  put(sparse, 8, 2147483647, 4);
  put(sparse, 12, 5, 4);
  put(sparse, 16, 65536, 4);
  put(sparse, 20, 2097152, 4);
  assert(filegdb::parse_index(empty, sparse, [](auto, auto) { assert(false); }).empty());
  if (argc == 1)
    return 0;
  if (argc != 3)
    return 2;
  try {
    auto table = file(argv[1]), index = file(argv[2]);
    auto header = filegdb::parse_table_header(table, table.size());
    std::uint64_t n{};
    for (unsigned i = 0; i < 4; ++i)
      n |= std::uint64_t(table.at(header.descriptor_offset + i)) << (8 * i);
    auto schema =
        filegdb::parse_schema(header, std::span(table).subspan(header.descriptor_offset, n + 4));
    auto read = [&](std::uint64_t at, std::span<std::uint8_t> out) {
      assert(at <= table.size() && out.size() <= table.size() - at);
      std::copy_n(table.data() + at, out.size(), out.data());
    };
    auto rows = filegdb::parse_index(schema, index, read);
    for (auto const& row : rows)
      std::cout << row.object_id << ' ' << row.offset << ' ' << row.bytes << '\n';
  } catch (StatusError const& error) {
    std::cout << "STATUS " << error.status() << '\n';
  }
}
