// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host-side FlatGeobuf header, column schema, CRS and packed Hilbert R-tree
// handling for the FlatGeobuf source. Pure C++: no CUDA or libcudf
// dependency, so the dependency-free build unit-tests it. Every FlatBuffer
// read is bounds-checked (the verifier never trusts an offset, length or
// vtable) and every rejection is a StatusError.

#include "cugeo/geometry/cudf/api.h"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail::fgb {

// Magic "fgb" 3 "fgb" <patch>: readers check the first seven bytes (GDAL
// writes patch 1, the reference writers 0).
inline constexpr std::uint64_t kPrefixBytes = 12;  // magic + header size
inline constexpr std::uint64_t kMaximumHeaderBytes = std::uint64_t{64} << 20;
inline constexpr std::uint64_t kNodeItemBytes = 40;
// A property column index is a u16.
inline constexpr std::uint64_t kMaximumColumns = 65536;

// FlatGeobuf ColumnType.
enum class ColumnType : std::uint8_t {
  Byte = 0,
  UByte = 1,
  Bool = 2,
  Short = 3,
  UShort = 4,
  Int = 5,
  UInt = 6,
  Long = 7,
  ULong = 8,
  Float = 9,
  Double = 10,
  String = 11,
  Json = 12,
  DateTime = 13,
  Binary = 14,
};
inline constexpr std::uint8_t kLastColumnType = 14;

struct Column final {
  std::string name;  // UTF-8, nonempty
  ColumnType type{};
  bool nullable{true};
};

struct Header final {
  // FlatGeobuf GeometryType: 0 Unknown, 1 Point ... 6 MultiPolygon,
  // 7 GeometryCollection, 8..17 curves, surfaces, TIN and Triangle.
  std::uint32_t geometry_type{};
  bool has_z{}, has_m{}, has_t{}, has_tm{};
  std::uint64_t features_count{};
  std::uint16_t index_node_size{16};
  std::vector<Column> columns;
  // 0 without a CRS; the EPSG code for an EPSG CRS (org "EPSG", any case, and
  // a positive code, or code_string "EPSG:<code>"); -1 for any other CRS.
  std::int32_t srid{};
  // Full WKT when present, otherwise a recognized "EPSG:<code>" or empty.
  std::string crs;
  cugeo_geometry_cudf_geometry_crs_format crs_format{};
  std::string name;
  // File offset of the index section (or of the features when there is no
  // index): 12 + the header FlatBuffer size.
  std::uint64_t header_end{};
  bool indexed() const noexcept {
    return index_node_size != 0 && features_count != 0;
  }
};

// Validates the magic and returns the header FlatBuffer size.
std::uint32_t parse_prefix(std::span<std::uint8_t const> prefix,
                           std::uint64_t file_bytes);

// Parses the header FlatBuffer (the bytes after the 12-byte prefix).
Header parse_header(std::span<std::uint8_t const> header);

// CUGEO_GEOMETRY_CUDF_FAMILY_* mask the header geometry type admits (every decodable
// family for Unknown, GEOMETRYCOLLECTION for 7, 0 for curves and surfaces)
// and its CUGEO_GEOMETRY_CUDF_AXES_* (has_z, has_m).
std::uint32_t header_family_mask(Header const& header) noexcept;
std::uint32_t header_axes(Header const& header) noexcept;

// Packed Hilbert R-tree layout. levels[0] is the leaf level; each entry is
// the half-open node index range of that level (the root level is last and
// stored first in the file).
struct Tree final {
  std::vector<std::array<std::uint64_t, 2>> levels;
  std::uint64_t node_count{};
  std::uint64_t bytes{};
};
// Layout of an index over features leaves. available_bytes bounds it (the
// bytes after the header): a count whose leaf level alone cannot fit is
// rejected before any level is computed, and every step is checked, so a
// crafted count can neither wrap nor allocate.
Tree tree_layout(std::uint64_t features, std::uint16_t node_size,
                 std::uint64_t available_bytes);

struct NodeItem final {
  double min_x, min_y, max_x, max_y;
  std::uint64_t offset;
};
NodeItem decode_node(std::uint8_t const* bytes) noexcept;

// A selected feature: its ordinal in file order and its byte offset
// relative to the start of the features section.
struct Hit final {
  std::uint64_t index;
  std::uint64_t offset;
};

// Reads count consecutive node items starting at node index first.
using NodeReader =
    std::function<void(std::uint64_t first, std::uint64_t count, NodeItem* out)>;

// Hits of every leaf whose box intersects [min_x, max_x] x [min_y, max_y]
// (closed; a NaN bound never excludes), in feature order. Traverses the tree
// level by level from the root, reading only the child ranges of
// intersecting nodes (as flatgeobuf's streamSearch). Child pointers are
// checked against the level below and leaf offsets against data_bytes and
// strict feature order.
std::vector<Hit> search(Tree const& tree, std::uint16_t node_size,
                        std::array<double, 4> const& box,
                        std::uint64_t data_bytes, NodeReader const& read);

// Walks size-prefixed features from the start of bytes; every feature's
// size prefix must fit and the walk must end exactly at bytes.size().
std::vector<std::uint64_t> walk_features(std::span<std::uint8_t const> bytes);

// Sections of a file of file_bytes bytes whose header ends at
// header.header_end (<= file_bytes). The index, when present, must fit
// after the header; a nonzero features_count must fit the features section
// at four bytes (one size prefix) per feature.
struct FileLayout final {
  std::optional<Tree> tree;
  std::uint64_t data_start{};  // file offset of the features section
  std::uint64_t data_bytes{};
};
FileLayout file_layout(Header const& header, std::uint64_t file_bytes);

// Reads size bytes at offset (relative to the features section).
using ByteReader =
    std::function<void(std::uint64_t offset, std::uint64_t size, std::uint8_t* out)>;

// Checks that the index offsets span the features section: leaf 0 is at
// offset 0 and the last leaf's feature (by its size prefix) ends exactly at
// data_bytes. With the per-run checks of select_box, every selected feature
// is then delimited by index offsets that tile the section at both ends.
void check_index_span(FileLayout const& layout, std::uint64_t features,
                      NodeReader const& read_nodes, ByteReader const& read_bytes);

// Host staging bounds: rows (<= the context's maximum_rows and the libcudf
// size_type bound) and staged feature bytes. Exceeding either is
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, checked before the bytes are read when the header
// makes that possible.
struct Budget final {
  std::uint64_t rows{};
  std::uint64_t bytes{};
};

// Selected features packed in file order: bytes holds the size-prefixed
// features, offsets the byte offset of each row in bytes and feature_index
// its file-order feature ordinal.
struct Selection final {
  std::vector<std::uint8_t> bytes;
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint64_t> feature_index;
};

// Every feature: the whole features section, walked. A nonzero
// features_count must equal the walked count.
Selection select_all(FileLayout const& layout, std::uint64_t features_count,
                     Budget const& budget, ByteReader const& read_bytes);

// The features whose index box intersects box (see search): only the
// visited node ranges and the byte runs of consecutive hits are read; a run
// ends at the next leaf's offset or at data_bytes, and each feature's size
// prefix must equal the distance to the next offset.
Selection select_box(FileLayout const& layout, std::uint64_t features_count,
                     std::uint16_t node_size, std::array<double, 4> const& box,
                     Budget const& budget, NodeReader const& read_nodes,
                     ByteReader const& read_bytes);

}
