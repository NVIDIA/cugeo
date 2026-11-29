// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Dependency-free checks of the host FlatGeobuf header, CRS and packed
// Hilbert R-tree handling behind the FlatGeobuf source: header fields and
// column typing of the GDAL-written fixtures, EPSG resolution, the R-tree
// layout and search against a brute-force leaf scan, the feature walk and
// typed rejections of corrupt headers (including bit-flip fuzzing). Feature
// FlatBuffers are checked on the device (live_flatgeobuf_source_test).
#include "api_boundary.hpp"
#include "fgb_format.hpp"
#include "support/expect_status.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace cugeo::geometry::cudf::detail;
using namespace cugeo::geometry::cudf::detail::fgb;

namespace {

using cugeo::geometry::cudf::test::expect_status;

std::string fixtures;

std::vector<std::uint8_t> file(std::string const& name) {
  std::ifstream in{fixtures + "/" + name, std::ios::binary};
  if (!in) {
    std::fprintf(stderr, "missing fixture %s\n", name.c_str());
    std::abort();
  }
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Overwrites the header's features_count (field 8) in place.
void patch_features_count(std::vector<std::uint8_t>& bytes, std::uint64_t value) {
  std::uint32_t root{};
  std::memcpy(&root, bytes.data() + 12, 4);
  auto const table = 12 + std::uint64_t{root};
  std::int32_t soffset{};
  std::memcpy(&soffset, bytes.data() + table, 4);
  auto const vtable = table - soffset;
  std::uint16_t vt_size{}, field{};
  std::memcpy(&vt_size, bytes.data() + vtable, 2);
  assert(4 + 2 * 8 + 2 <= vt_size);
  std::memcpy(&field, bytes.data() + vtable + 4 + 2 * 8, 2);
  assert(field != 0);
  std::memcpy(bytes.data() + table + field, &value, 8);
}

Header header_of(std::vector<std::uint8_t> const& bytes) {
  auto const size = parse_prefix(bytes, bytes.size());
  auto header = parse_header(std::span<std::uint8_t const>{bytes}.subspan(kPrefixBytes, size));
  header.header_end = kPrefixBytes + size;
  return header;
}

void headers() {
  auto const points = header_of(file("points.fgb"));
  assert(points.geometry_type == 1 && !points.has_z && !points.has_m);
  assert(points.features_count == 200 && points.index_node_size == 16 && points.indexed());
  assert(points.srid == 0 && points.crs.empty());
  std::vector<std::pair<std::string, ColumnType>> const want{
      {"id", ColumnType::Int},       {"name", ColumnType::String},
      {"value", ColumnType::Double}, {"big", ColumnType::Long},
      {"flag", ColumnType::Bool},    {"small", ColumnType::Short},
      {"ratio", ColumnType::Float},  {"stamp", ColumnType::DateTime},
      {"blob", ColumnType::Binary},  {"meta", ColumnType::Json}};
  assert(points.columns.size() == want.size());
  for (std::size_t i = 0; i < want.size(); ++i)
    assert(points.columns[i].name == want[i].first && points.columns[i].type == want[i].second &&
           points.columns[i].nullable);
  assert(header_family_mask(points) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT && header_axes(points) == CUGEO_GEOMETRY_CUDF_AXES_XY);

  auto const noindex = header_of(file("points_noindex.fgb"));
  assert(noindex.index_node_size == 0 && !noindex.indexed());

  auto const polygons = header_of(file("multipolygons.fgb"));
  assert(polygons.geometry_type == 6 && polygons.srid == 4326 &&
         polygons.crs_format == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT && polygons.crs.starts_with("GEOGCRS["));
  assert(header_family_mask(polygons) == CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON);
  auto const mercator = header_of(file("crs_3857.fgb"));
  assert(mercator.srid == 3857 && mercator.crs_format == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT &&
         mercator.crs.starts_with("PROJCRS["));
  for (auto const& [name, declaration] : {
           std::pair{"multipolygons.fgb", polygons.crs}, std::pair{"crs_3857.fgb", mercator.crs}}) {
    auto data = file(name);
    auto const at = std::search(data.begin(), data.end(), declaration.begin(), declaration.end(),
                                std::equal_to<std::uint8_t>{});
    assert(at >= data.begin() + 4 && at != data.end());
    std::uint32_t stored_length{};
    std::memcpy(&stored_length, &*(at - 4), sizeof(stored_length));
    assert(stored_length == declaration.size());
    *at = 0xff;
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)header_of(data); }, "invalid full WKT with EPSG id");
  }

  auto const lines = header_of(file("lines_zm.fgb"));
  assert(lines.has_z && lines.has_m && header_axes(lines) == CUGEO_GEOMETRY_CUDF_AXES_XYZM);
  assert(header_axes(header_of(file("polygons_z.fgb"))) == CUGEO_GEOMETRY_CUDF_AXES_XYZ);
  assert(header_axes(header_of(file("multilines_m.fgb"))) == CUGEO_GEOMETRY_CUDF_AXES_XYM);
  auto const mixed = header_of(file("mixed_regions.fgb"));
  assert(mixed.geometry_type == 0 && header_family_mask(mixed) == 0x3fu);

  auto const types = header_of(file("all_types.fgb"));
  assert(types.columns.size() == 15);
  for (std::size_t i = 0; i < 15; ++i)
    assert(static_cast<unsigned>(types.columns[i].type) == i);
  std::puts("headers PASS");
}

constexpr std::uint64_t kLarge = std::uint64_t{1} << 50;

void crs_headers() {
  std::ifstream input{fixtures + "/crs/cases.tsv"};
  assert(input);
  std::set<std::string> checked;
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream fields{line};
    std::string name;
    std::int32_t srid{};
    assert(fields >> name >> srid);
    if (!checked.insert(name).second) continue;
    auto data = file("crs/" + name);
    auto const header = header_of(data);
    assert(header.srid == srid);
    if (srid < 0) {
      assert(header.crs.starts_with("PROJCS["));
      auto const at = std::search(data.begin(), data.end(), header.crs.begin(), header.crs.end(),
                                  std::equal_to<std::uint8_t>{});
      assert(at != data.end());
      *at = 0xff;
      expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)header_of(data); }, "invalid CRS UTF-8");
    } else {
      assert(header.crs == (srid == 0 ? "" : "EPSG:" + std::to_string(srid)));
    }
  }
  assert(!checked.empty());
}

void layouts() {
  auto const one = tree_layout(1, 16, kLarge);
  assert(one.node_count == 2 && one.levels.size() == 2);
  assert(one.levels[0][0] == 1 && one.levels[0][1] == 2 && one.levels[1][0] == 0);
  auto const seventeen = tree_layout(17, 16, kLarge);
  assert(seventeen.node_count == 20 && seventeen.levels.size() == 3);
  assert(seventeen.levels[2][0] == 0 && seventeen.levels[2][1] == 1);
  assert(seventeen.levels[1][0] == 1 && seventeen.levels[1][1] == 3);
  assert(seventeen.levels[0][0] == 3 && seventeen.levels[0][1] == 20);
  assert(seventeen.bytes == 800);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [] { (void)tree_layout(0, 16, kLarge); }, "empty index");
  // The index must fit the bytes after the header, exactly.
  (void)tree_layout(17, 16, 800);
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [] { (void)tree_layout(17, 16, 799); }, "index past the file");
  // Crafted counts near the u64 range neither wrap (the parent count of
  // UINT64_MAX once wrapped to 0 and looped forever) nor allocate.
  constexpr auto kMax = std::numeric_limits<std::uint64_t>::max();
  for (std::uint64_t const features :
       {kMax, kMax - 1, kMax - 14, kMax - 15, kMax / kNodeItemBytes,
        kMax / kNodeItemBytes + 1, (kMax / kNodeItemBytes) - 1}) {
    for (std::uint16_t const node_size : {std::uint16_t{2}, std::uint16_t{16},
                                          std::uint16_t{65535}}) {
      expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)tree_layout(features, node_size, kMax); },
                    "near-wrap count");
      expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)tree_layout(features, node_size, kLarge); },
                    "near-wrap count, bounded file");
    }
  }
  // A large valid count lays out without materializing nodes.
  auto const big = tree_layout(std::uint64_t{1} << 40, 16, kMax);
  assert(big.levels.size() == 11 && big.levels[0][1] == big.node_count);
  std::puts("layouts PASS");
}

// file_layout bounds features_count by the index and the features section.
void file_layouts() {
  auto bytes = file("points.fgb");
  auto header = header_of(bytes);
  auto const layout = file_layout(header, bytes.size());
  assert(layout.tree && layout.data_start == header.header_end + layout.tree->bytes);
  assert(layout.data_start + layout.data_bytes == bytes.size());
  constexpr auto kMax = std::numeric_limits<std::uint64_t>::max();
  for (std::uint64_t const count : {kMax, kMax - 15, kMax / kNodeItemBytes,
                                    std::uint64_t{bytes.size()}}) {
    auto patched = bytes;
    patch_features_count(patched, count);
    auto const crafted = header_of(patched);
    assert(crafted.features_count == count);
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)file_layout(crafted, patched.size()); },
                  "crafted features_count");
  }
  // Unindexed: the count must fit the section at four bytes per feature.
  auto noindex = header_of(file("points_noindex.fgb"));
  noindex.features_count = kMax;
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)file_layout(noindex, noindex.header_end + 64); },
                "unindexed count");
  std::puts("file layouts PASS");
}

// Search of grid_indexed.fgb against a brute-force filter of every leaf.
void search_oracle() {
  auto const bytes = file("grid_indexed.fgb");
  auto const header = header_of(bytes);
  auto const tree = tree_layout(header.features_count, header.index_node_size,
                                bytes.size() - header.header_end);
  auto const index = header.header_end;
  auto const data_bytes = bytes.size() - index - tree.bytes;
  std::uint64_t reads = 0, read_nodes = 0;
  NodeReader const read = [&](std::uint64_t first, std::uint64_t count, NodeItem* out) {
    ++reads;
    read_nodes += count;
    for (std::uint64_t i = 0; i < count; ++i)
      out[i] = decode_node(bytes.data() + index + (first + i) * kNodeItemBytes);
  };
  std::vector<NodeItem> leaves;
  for (auto i = tree.levels[0][0]; i < tree.levels[0][1]; ++i)
    leaves.push_back(decode_node(bytes.data() + index + i * kNodeItemBytes));
  std::mt19937_64 random{7};
  std::uniform_real_distribution<double> coordinate{-5.0, 55.0};
  std::uniform_real_distribution<double> extent{0.0, 12.0};
  for (int trial = 0; trial < 300; ++trial) {
    std::array<double, 4> box;
    box[0] = coordinate(random);
    box[1] = coordinate(random);
    box[2] = box[0] + (trial % 10 == 0 ? 0.0 : extent(random));
    box[3] = box[1] + (trial % 10 == 0 ? 0.0 : extent(random));
    reads = read_nodes = 0;
    auto const hits = search(tree, header.index_node_size, box, data_bytes, read);
    std::vector<Hit> want;
    for (std::uint64_t i = 0; i < leaves.size(); ++i) {
      auto const& item = leaves[i];
      if (!(item.max_x < box[0] || item.max_y < box[1] || item.min_x > box[2] ||
            item.min_y > box[3]))
        want.push_back({i, item.offset});
    }
    assert(hits.size() == want.size());
    for (std::size_t i = 0; i < hits.size(); ++i)
      assert(hits[i].index == want[i].index && hits[i].offset == want[i].offset);
    // A small box visits a small part of the tree.
    if (box[2] - box[0] < 3 && box[3] - box[1] < 3) assert(read_nodes < tree.node_count / 4);
  }
  // The whole extent selects every feature.
  auto const all = search(tree, header.index_node_size, {-1e300, -1e300, 1e300, 1e300},
                          data_bytes, read);
  assert(all.size() == header.features_count);
  // A corrupt child pointer is a typed rejection.
  auto corrupt = bytes;
  std::uint64_t const bad = 0;  // points back at the root level
  std::memcpy(corrupt.data() + index + 32, &bad, 8);
  NodeReader const read_corrupt = [&](std::uint64_t first, std::uint64_t count, NodeItem* out) {
    for (std::uint64_t i = 0; i < count; ++i)
      out[i] = decode_node(corrupt.data() + index + (first + i) * kNodeItemBytes);
  };
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] {
    (void)search(tree, header.index_node_size, {-1e300, -1e300, 1e300, 1e300}, data_bytes,
                 read_corrupt);
  }, "child pointer");
  std::puts("search oracle PASS");
}

void walks() {
  auto const bytes = file("points_noindex.fgb");
  auto const header = header_of(bytes);
  auto const offsets =
      walk_features(std::span<std::uint8_t const>{bytes}.subspan(header.header_end));
  assert(offsets.size() == 200 && offsets[0] == 0);
  auto const size = file("corrupt_feature_size.fgb");
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] {
    (void)walk_features(std::span<std::uint8_t const>{size}.subspan(header.header_end));
  }, "feature size");
  std::vector<std::uint8_t> const tail{1, 0};
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)walk_features(tail); }, "truncated prefix");
  std::puts("walks PASS");
}

void rejections() {
  auto const corrupt = file("corrupt_header.fgb");
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)parse_prefix(corrupt, corrupt.size()); },
                "header size");
  auto bytes = file("points.fgb");
  bytes[3] = 2;
  expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { (void)parse_prefix(bytes, bytes.size()); }, "version");
  // Any patch byte is accepted.
  bytes = file("points.fgb");
  bytes[7] = 9;
  (void)header_of(bytes);

  // Typed rejections from header mutations; the offsets come from parsing.
  auto const base = file("all_types.fgb");
  auto const size = parse_prefix(base, base.size());
  auto mutate = [&](std::function<void(std::vector<std::uint8_t>&)> const& change,
                    char const* what) {
    auto copy = base;
    change(copy);
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] {
      (void)parse_header(std::span<std::uint8_t const>{copy}.subspan(kPrefixBytes, size));
    }, what);
  };
  mutate([](auto& b) { std::uint32_t const root = 0x7fffffff; std::memcpy(b.data() + 12, &root, 4); },
         "root offset");
  mutate([](auto& b) { b.resize(b.size()); std::memset(b.data() + 16, 0xff, 4); },
         "vtable offset");
  std::puts("rejections PASS");
}

// The whole host pipeline over one file image: prefix, header, layout,
// index span, then a full scan and index searches. Every step either
// succeeds or throws a StatusError, and every read stays inside the image
// (checked here; ASan/UBSan builds check the rest).
void exercise(std::vector<std::uint8_t> const& bytes) {
  auto const size = parse_prefix(bytes, bytes.size());
  auto header = parse_header(std::span<std::uint8_t const>{bytes}.subspan(kPrefixBytes, size));
  header.header_end = kPrefixBytes + size;
  auto const layout = file_layout(header, bytes.size());
  NodeReader const nodes = [&](std::uint64_t first, std::uint64_t count, NodeItem* out) {
    if (!layout.tree || first > layout.tree->node_count ||
        count > layout.tree->node_count - first) {
      std::fprintf(stderr, "node read outside the index\n");
      std::abort();
    }
    for (std::uint64_t i = 0; i < count; ++i)
      out[i] = decode_node(bytes.data() + header.header_end + (first + i) * kNodeItemBytes);
  };
  ByteReader const read = [&](std::uint64_t offset, std::uint64_t count, std::uint8_t* out) {
    if (offset > layout.data_bytes || count > layout.data_bytes - offset) {
      std::fprintf(stderr, "byte read outside the features\n");
      std::abort();
    }
    std::memcpy(out, bytes.data() + layout.data_start + offset, count);
  };
  check_index_span(layout, header.features_count, nodes, read);
  Budget const budget{std::uint64_t{1} << 20, std::uint64_t{1} << 30};
  auto const all = select_all(layout, header.features_count, budget, read);
  assert(all.offsets.size() == all.feature_index.size());
  if (!layout.tree) return;
  for (auto const& box : {std::array<double, 4>{-1e300, -1e300, 1e300, 1e300},
                          std::array<double, 4>{10, 10, 40, 30},
                          std::array<double, 4>{0, 0, 0, 0}}) {
    auto const hits = select_box(layout, header.features_count, header.index_node_size, box,
                                 budget, nodes, read);
    assert(hits.offsets.size() == hits.feature_index.size());
    for (auto const offset : hits.offsets) assert(offset < hits.bytes.size());
  }
}

// Bit flips anywhere in a header, index or feature: exercise either succeeds
// or throws a StatusError; it never reads out of bounds.
void fuzz() {
  for (auto const* name : {"points.fgb", "all_types.fgb", "multipolygons.fgb",
                           "grid_indexed.fgb", "points_noindex.fgb"}) {
    auto const base = file(name);
    exercise(base);
    auto const size = parse_prefix(base, base.size());
    std::mt19937_64 random{11};
    std::uniform_int_distribution<std::uint64_t> header_byte{kPrefixBytes,
                                                             kPrefixBytes + size - 1};
    std::uniform_int_distribution<std::uint64_t> any_byte{kPrefixBytes, base.size() - 1};
    unsigned rejected = 0;
    for (int trial = 0; trial < 4000; ++trial) {
      auto copy = base;
      for (int flips = 0; flips < 1 + trial % 4; ++flips) {
        auto const at = trial % 2 == 0 ? header_byte(random) : any_byte(random);
        copy[at] ^= static_cast<std::uint8_t>(1u << (random() % 8));
      }
      try {
        exercise(copy);
      } catch (StatusError const&) {
        ++rejected;
      }
    }
    assert(rejected > 0);
  }
  // Crafted counts through the whole pipeline.
  for (auto const count : {std::numeric_limits<std::uint64_t>::max(),
                           std::numeric_limits<std::uint64_t>::max() / kNodeItemBytes,
                           std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{199}}) {
    auto copy = file("points.fgb");
    patch_features_count(copy, count);
    // 0 (unknown) drops the index, whose bytes then fail the feature walk.
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { exercise(copy); }, "crafted count pipeline");
  }
  std::puts("fuzz PASS");
}

}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <flatgeobuf fixtures>\n", argv[0]);
    return 2;
  }
  fixtures = argv[1];
  headers();
  crs_headers();
  layouts();
  file_layouts();
  search_oracle();
  walks();
  rejections();
  fuzz();
  return 0;
}
