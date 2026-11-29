// SPDX-FileCopyrightText: Copyright (c) 2018-2020, Björn Harrtell <bjorn at wololo dot org>
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// tree_layout is adapted from FlatGeobuf's PackedRTree::generateLevelBounds; see
// cugeo-geometry/NOTICE.

#include "fgb_format.hpp"

#include "api_boundary.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace cugeo::geometry::cudf::detail::fgb {
namespace {

[[noreturn]] void corrupt(std::string_view what) {
  throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                    std::string{"invalid FlatGeobuf header: "} + std::string{what});
}

template <class T>
T load(std::uint8_t const* p) noexcept {
  T value;
  std::memcpy(&value, p, sizeof(T));
  return value;
}

// A bounds-checked view of one FlatBuffer. Offsets are relative to its start.
class Buffer final {
 public:
  explicit Buffer(std::span<std::uint8_t const> bytes) : bytes_(bytes) {}

  struct Table {
    std::uint64_t at{};       // table start
    std::uint64_t vtable{};   // vtable start
    std::uint16_t vt_size{};  // vtable bytes
    std::uint16_t size{};     // inline table bytes
  };

  std::uint64_t size() const noexcept { return bytes_.size(); }

  template <class T>
  T scalar(std::uint64_t at) const {
    if (at > size() || size() - at < sizeof(T)) corrupt("read past the header");
    return load<T>(bytes_.data() + at);
  }

  Table table(std::uint64_t at) const {
    Table result;
    result.at = at;
    auto const soffset = static_cast<std::int64_t>(scalar<std::int32_t>(at));
    auto const vtable = static_cast<std::int64_t>(at) - soffset;
    if (vtable < 0 || static_cast<std::uint64_t>(vtable) + 4 > size())
      corrupt("vtable outside the buffer");
    result.vtable = static_cast<std::uint64_t>(vtable);
    result.vt_size = scalar<std::uint16_t>(result.vtable);
    result.size = scalar<std::uint16_t>(result.vtable + 2);
    if (result.vt_size < 4 || result.vt_size % 2 != 0 ||
        result.vtable + result.vt_size > size())
      corrupt("malformed vtable");
    if (result.size < 4 || at + result.size > size()) corrupt("table outside the buffer");
    return result;
  }

  // Position of field `index` (width bytes inline), or 0 when absent.
  std::uint64_t field(Table const& table, unsigned index, unsigned width) const {
    auto const entry = 4u + 2u * index;
    if (entry + 2u > table.vt_size) return 0;
    auto const offset = scalar<std::uint16_t>(table.vtable + entry);
    if (offset == 0) return 0;
    if (offset < 4 || offset + width > table.size) corrupt("field outside its table");
    return table.at + offset;
  }

  // Target of the uoffset stored at `at`.
  std::uint64_t follow(std::uint64_t at) const {
    auto const target = at + scalar<std::uint32_t>(at);
    if (target >= size()) corrupt("offset outside the buffer");
    return target;
  }

  // [start, start + count * width) of the vector at `at`.
  std::pair<std::uint64_t, std::uint64_t> vector(std::uint64_t at,
                                                 std::uint64_t width) const {
    auto const target = follow(at);
    auto const count = static_cast<std::uint64_t>(scalar<std::uint32_t>(target));
    auto const start = target + 4;
    if (start > size() || count > (size() - start) / width)
      corrupt("vector outside the buffer");
    return {start, count};
  }

  std::string string(std::uint64_t at) const {
    auto const [start, count] = vector(at, 1);
    return {reinterpret_cast<char const*>(bytes_.data() + start),
            static_cast<std::size_t>(count)};
  }

  template <class T>
  T optional(Table const& table, unsigned index, T fallback) const {
    auto const at = field(table, index, sizeof(T));
    return at == 0 ? fallback : scalar<T>(at);
  }

  std::string optional_string(Table const& table, unsigned index) const {
    auto const at = field(table, index, 4);
    return at == 0 ? std::string{} : string(at);
  }

 private:
  std::span<std::uint8_t const> bytes_;
};

std::string upper(std::string_view text) {
  std::string out{text};
  for (auto& c : out)
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  return out;
}

bool utf8(std::string const& text) {
  return valid_utf8(reinterpret_cast<std::uint8_t const*>(text.data()), text.size());
}

// "EPSG:<code>" (any case, optional spaces) to its code, 0 otherwise.
std::int32_t epsg_code_string(std::string_view text) {
  auto const value = upper(text);
  std::string_view view{value};
  while (!view.empty() && view.front() == ' ') view.remove_prefix(1);
  while (!view.empty() && view.back() == ' ') view.remove_suffix(1);
  if (!view.starts_with("EPSG:")) return 0;
  view.remove_prefix(5);
  if (view.empty() || view.size() > 9) return 0;
  std::int32_t code = 0;
  for (auto c : view) {
    if (c < '0' || c > '9') return 0;
    code = code * 10 + (c - '0');
  }
  return code;
}

}

std::uint32_t parse_prefix(std::span<std::uint8_t const> prefix,
                           std::uint64_t file_bytes) {
  static constexpr std::uint8_t magic[7] = {'f', 'g', 'b', 3, 'f', 'g', 'b'};
  if (prefix.size() < kPrefixBytes || file_bytes < kPrefixBytes ||
      std::memcmp(prefix.data(), magic, sizeof(magic)) != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "not a FlatGeobuf v3 file (magic bytes)");
  auto const size = load<std::uint32_t>(prefix.data() + 8);
  if (size < 8 || size > kMaximumHeaderBytes)
    corrupt("implausible header size");
  if (size > file_bytes - kPrefixBytes) corrupt("header extends past the file");
  return size;
}

Header parse_header(std::span<std::uint8_t const> bytes) {
  Buffer const b{bytes};
  if (b.size() < 8) corrupt("header shorter than a FlatBuffer root");
  auto const root = b.table(b.follow(0));
  Header header;
  header.name = b.optional_string(root, 0);
  if (auto const at = b.field(root, 1, 4); at != 0) {
    auto const [start, count] = b.vector(at, 8);
    if (count != 0 && count != 4 && count != 6 && count != 8)
      corrupt("envelope is not 4, 6 or 8 doubles");
    (void)start;
  }
  header.geometry_type = b.optional<std::uint8_t>(root, 2, 0);
  if (header.geometry_type > 17) corrupt("unknown geometry type");
  header.has_z = b.optional<std::uint8_t>(root, 3, 0) != 0;
  header.has_m = b.optional<std::uint8_t>(root, 4, 0) != 0;
  header.has_t = b.optional<std::uint8_t>(root, 5, 0) != 0;
  header.has_tm = b.optional<std::uint8_t>(root, 6, 0) != 0;
  if (auto const at = b.field(root, 7, 4); at != 0) {
    auto const [start, count] = b.vector(at, 4);
    if (count > kMaximumColumns) corrupt("more than 65536 columns");
    std::unordered_set<std::string> names;
    for (std::uint64_t i = 0; i < count; ++i) {
      auto const column = b.table(b.follow(start + 4 * i));
      auto const name_at = b.field(column, 0, 4);
      if (name_at == 0) corrupt("column without a name");
      Column value;
      value.name = b.string(name_at);
      if (value.name.empty() || !utf8(value.name)) corrupt("column name is not nonempty UTF-8");
      auto const type = b.optional<std::uint8_t>(column, 1, 0);
      if (type > kLastColumnType) corrupt("unknown column type in column " + value.name);
      value.type = static_cast<ColumnType>(type);
      value.nullable = b.optional<std::uint8_t>(column, 7, 1) != 0;
      // The geometry is published as "geometry".
      if (upper(value.name) == "GEOMETRY")
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                          "FlatGeobuf column 'geometry' collides with the geometry column");
      if (!names.insert(value.name).second)
        corrupt("duplicate column name " + value.name);
      header.columns.push_back(std::move(value));
    }
  }
  header.features_count = b.optional<std::uint64_t>(root, 8, 0);
  header.index_node_size = b.optional<std::uint16_t>(root, 9, 16);
  if (header.index_node_size == 1) corrupt("index node size 1");
  if (auto const at = b.field(root, 10, 4); at != 0) {
    auto const crs = b.table(b.follow(at));
    auto const org = b.optional_string(crs, 0);
    auto const code = b.optional<std::int32_t>(crs, 1, 0);
    auto const wkt = b.optional_string(crs, 4);
    auto const code_string = b.optional_string(crs, 5);
    std::int32_t srid = 0;
    if (upper(org) == "EPSG" && code > 0) srid = code;
    else if (auto const parsed = epsg_code_string(code_string); parsed > 0) srid = parsed;
    // An empty CRS table (no org, code, WKT or code string) is no CRS.
    auto const empty = org.empty() && code == 0 && wkt.empty() && code_string.empty();
    header.srid = srid > 0 ? srid : empty ? 0 : -1;
    header.crs = !wkt.empty() ? wkt : srid > 0 ? "EPSG:" + std::to_string(srid) : "";
    header.crs_format = !wkt.empty() ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT
        : srid > 0 ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_TEXT : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE;
    if (!utf8(header.crs)) corrupt("CRS WKT is not UTF-8");
  }
  return header;
}

std::uint32_t header_family_mask(Header const& header) noexcept {
  switch (header.geometry_type) {
    case 0: return CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON |
                   CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING |
                   CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
    case 1: return CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    case 2: return CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING;
    case 3: return CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
    case 4: return CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT;
    case 5: return CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING;
    case 6: return CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
    case 7: return CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION;
    default: return 0;
  }
}

std::uint32_t header_axes(Header const& header) noexcept {
  return header.has_z ? (header.has_m ? CUGEO_GEOMETRY_CUDF_AXES_XYZM : CUGEO_GEOMETRY_CUDF_AXES_XYZ)
                      : (header.has_m ? CUGEO_GEOMETRY_CUDF_AXES_XYM : CUGEO_GEOMETRY_CUDF_AXES_XY);
}

Tree tree_layout(std::uint64_t features, std::uint16_t node_size,
                 std::uint64_t available_bytes) {
  if (node_size < 2) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "R-tree node size");
  if (features == 0) corrupt("an index over zero features");
  // The leaf level alone needs features node items.
  if (features > available_bytes / kNodeItemBytes)
    corrupt("index of " + std::to_string(features) + " features extends past the file");
  // As flatgeobuf's generateLevelBounds: a level of n nodes has
  // ceil(n / node_size) parents, until a level of one node. n only
  // decreases, and total <= available_bytes / kNodeItemBytes is checked
  // before every addition, so neither wraps.
  auto const limit = available_bytes / kNodeItemBytes;
  std::vector<std::uint64_t> counts;
  std::uint64_t n = features;
  std::uint64_t total = n;
  counts.push_back(n);
  do {
    n = n / node_size + (n % node_size != 0 ? 1 : 0);
    if (n > limit - total) corrupt("index extends past the file");
    total += n;
    counts.push_back(n);
  } while (n != 1);
  Tree tree;
  tree.node_count = total;
  tree.bytes = total * kNodeItemBytes;
  std::uint64_t offset = total;
  for (auto count : counts) {
    offset -= count;
    tree.levels.push_back({offset, offset + count});
  }
  return tree;
}

NodeItem decode_node(std::uint8_t const* p) noexcept {
  return {load<double>(p), load<double>(p + 8), load<double>(p + 16),
          load<double>(p + 24), load<std::uint64_t>(p + 32)};
}

std::vector<Hit> search(Tree const& tree, std::uint16_t node_size,
                        std::array<double, 4> const& box,
                        std::uint64_t data_bytes, NodeReader const& read) {
  auto const intersects = [&box](NodeItem const& item) {
    // Closed intervals; a NaN comparison never excludes.
    return !(item.max_x < box[0] || item.max_y < box[1] ||
             item.min_x > box[2] || item.min_y > box[3]);
  };
  auto const leaves = tree.levels.front();
  std::vector<Hit> hits;
  std::deque<std::pair<std::uint64_t, std::size_t>> queue{{0, tree.levels.size() - 1}};
  std::vector<NodeItem> items(node_size);
  while (!queue.empty()) {
    auto const [first, level] = queue.front();
    queue.pop_front();
    auto const bounds = tree.levels[level];
    auto const end = std::min<std::uint64_t>(first + node_size, bounds[1]);
    auto const count = end - first;
    read(first, count, items.data());
    for (std::uint64_t i = 0; i < count; ++i) {
      auto const& item = items[i];
      if (!intersects(item)) continue;
      if (level == 0) {
        hits.push_back({first + i - leaves[0], item.offset});
        continue;
      }
      auto const below = tree.levels[level - 1];
      if (item.offset < below[0] || item.offset >= below[1] ||
          (item.offset - below[0]) % node_size != 0)
        corrupt("R-tree child pointer outside its level");
      queue.push_back({item.offset, level - 1});
    }
  }
  std::sort(hits.begin(), hits.end(),
            [](Hit const& a, Hit const& b) { return a.index < b.index; });
  for (std::size_t i = 0; i < hits.size(); ++i) {
    if (hits[i].offset >= data_bytes ||
        (i != 0 && (hits[i].index == hits[i - 1].index ||
                    hits[i].offset <= hits[i - 1].offset)))
      corrupt("R-tree leaf offsets are not increasing feature offsets");
  }
  return hits;
}

std::vector<std::uint64_t> walk_features(std::span<std::uint8_t const> bytes) {
  std::vector<std::uint64_t> offsets;
  std::uint64_t at = 0;
  while (at < bytes.size()) {
    if (bytes.size() - at < 4)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "truncated FlatGeobuf feature size prefix");
    auto const size = load<std::uint32_t>(bytes.data() + at);
    if (size > bytes.size() - at - 4)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "FlatGeobuf feature " + std::to_string(offsets.size()) +
                            " extends past the file");
    offsets.push_back(at);
    at += 4 + static_cast<std::uint64_t>(size);
  }
  return offsets;
}

FileLayout file_layout(Header const& header, std::uint64_t file_bytes) {
  if (header.header_end > file_bytes)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "FlatGeobuf header end");
  FileLayout layout;
  layout.data_start = header.header_end;
  if (header.indexed()) {
    layout.tree = tree_layout(header.features_count, header.index_node_size,
                              file_bytes - header.header_end);
    layout.data_start += layout.tree->bytes;
  }
  layout.data_bytes = file_bytes - layout.data_start;
  if (header.features_count > layout.data_bytes / 4)
    corrupt("features_count " + std::to_string(header.features_count) +
            " exceeds the features section");
  return layout;
}

namespace {

[[noreturn]] void bad_index(std::string_view what) {
  throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                    std::string{"invalid FlatGeobuf index: "} + std::string{what});
}

void require_budget(std::uint64_t rows, std::uint64_t bytes, Budget const& budget) {
  if (rows > budget.rows)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "FlatGeobuf read of " + std::to_string(rows) +
                          " features exceeds the per-table row limit");
  if (bytes > budget.bytes)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "FlatGeobuf read of " + std::to_string(bytes) +
                          " feature bytes exceeds the input byte budget");
}

}

void check_index_span(FileLayout const& layout, std::uint64_t features,
                      NodeReader const& read_nodes, ByteReader const& read_bytes) {
  if (!layout.tree) return;
  auto const leaves = layout.tree->levels.front()[0];
  NodeItem first{}, last{};
  read_nodes(leaves, 1, &first);
  read_nodes(leaves + features - 1, 1, &last);
  if (first.offset != 0) bad_index("leaf 0 is not at the start of the features");
  if (last.offset >= layout.data_bytes || layout.data_bytes - last.offset < 4)
    bad_index("last leaf offset outside the features");
  std::uint8_t prefix[4];
  read_bytes(last.offset, 4, prefix);
  auto const size = load<std::uint32_t>(prefix);
  if (4 + static_cast<std::uint64_t>(size) != layout.data_bytes - last.offset)
    bad_index("the last feature does not end the file");
}

Selection select_all(FileLayout const& layout, std::uint64_t features_count,
                     Budget const& budget, ByteReader const& read_bytes) {
  // Bounded before any byte is read: the section size, and the header count
  // when it is known.
  require_budget(features_count, layout.data_bytes, budget);
  Selection result;
  result.bytes.resize(layout.data_bytes);
  read_bytes(0, layout.data_bytes, result.bytes.data());
  result.offsets = walk_features(result.bytes);
  if (features_count != 0 && result.offsets.size() != features_count)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      "FlatGeobuf holds " + std::to_string(result.offsets.size()) +
                          " features but its header declares " +
                          std::to_string(features_count));
  require_budget(result.offsets.size(), 0, budget);
  result.feature_index.resize(result.offsets.size());
  for (std::uint64_t i = 0; i < result.offsets.size(); ++i) result.feature_index[i] = i;
  return result;
}

Selection select_box(FileLayout const& layout, std::uint64_t features_count,
                     std::uint16_t node_size, std::array<double, 4> const& box,
                     Budget const& budget, NodeReader const& read_nodes,
                     ByteReader const& read_bytes) {
  if (!layout.tree) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "FlatGeobuf box without index");
  auto const& tree = *layout.tree;
  auto const hits = search(tree, node_size, box, layout.data_bytes, read_nodes);
  auto const leaves = tree.levels.front()[0];
  // Run ends first: every run is bounded before any feature byte is read.
  std::vector<std::array<std::uint64_t, 3>> runs;  // first hit, last hit, end
  std::uint64_t total = 0;
  for (std::size_t first = 0; first < hits.size();) {
    auto last = first;
    while (last + 1 < hits.size() && hits[last + 1].index == hits[last].index + 1) ++last;
    std::uint64_t end = layout.data_bytes;
    if (hits[last].index + 1 < features_count) {
      NodeItem next{};
      read_nodes(leaves + hits[last].index + 1, 1, &next);
      if (next.offset <= hits[last].offset || next.offset > layout.data_bytes)
        bad_index("leaf offsets are not increasing");
      end = next.offset;
    }
    if (last + 1 < hits.size() && end > hits[last + 1].offset)
      bad_index("leaf offsets are not increasing");
    total += end - hits[first].offset;  // runs are disjoint: <= data_bytes
    runs.push_back({first, last, end});
    first = last + 1;
  }
  require_budget(hits.size(), total, budget);
  Selection result;
  result.bytes.resize(total);
  std::uint64_t base = 0;
  for (auto const& [first, last, end] : runs) {
    auto const run_start = hits[first].offset;
    read_bytes(run_start, end - run_start, result.bytes.data() + base);
    for (auto i = first; i <= last; ++i) {
      auto const next = i == last ? end : hits[i + 1].offset;
      auto const at = base + (hits[i].offset - run_start);
      // The index offsets tile the selected features exactly.
      if (next - hits[i].offset < 4 ||
          4 + static_cast<std::uint64_t>(load<std::uint32_t>(result.bytes.data() + at)) !=
              next - hits[i].offset)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                          "invalid FlatGeobuf feature " + std::to_string(hits[i].index) +
                              ": size prefix disagrees with the index offsets");
      result.offsets.push_back(at);
      result.feature_index.push_back(hits[i].index);
    }
    base += end - run_start;
  }
  return result;
}

}
