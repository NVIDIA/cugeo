// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geopackage_plan.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <cctype>
#include <fcntl.h>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <unistd.h>

namespace cugeo::geometry::cudf::gpkg {
namespace {
[[noreturn]] void invalid(char const* message) { throw Error(Fault::invalid, message); }
std::uint64_t be(std::span<std::uint8_t const> bytes, std::size_t at, unsigned width) {
  if (at > bytes.size() || width > bytes.size() - at) invalid("truncated SQLite field");
  std::uint64_t value{};
  for (unsigned i = 0; i < width; ++i) value = value * 256 + bytes[at + i];
  return value;
}
std::uint64_t varint(std::span<std::uint8_t const> bytes, std::size_t& at) {
  std::uint64_t result{};
  for (unsigned i = 0; i < 9; ++i) {
    auto value = be(bytes, at++, 1);
    if (i == 8) return (result << 8) | value;
    result = (result << 7) | (value & 127);
    if (!(value & 128)) return result;
  }
  invalid("invalid SQLite varint");
}
std::uint64_t length(std::uint64_t tag) {
  if (tag < 5) return tag;
  if (tag == 5) return 6;
  if (tag < 8) return 8;
  if (tag < 10) return 0;
  if (tag < 12) invalid("reserved SQLite serial type");
  return (tag - 12) / 2;
}
std::vector<std::string> record(std::span<std::uint8_t const> bytes) {
  std::size_t at{};
  auto end = varint(bytes, at);
  if (end < at || end > bytes.size()) invalid("invalid metadata record header");
  std::size_t body = end;
  std::vector<std::string> result;
  while (at < end) {
    auto tag = varint(bytes.first(end), at), size = length(tag);
    if (body > bytes.size() || size > bytes.size() - body) invalid("truncated metadata record");
    if (tag >= 12) result.emplace_back(reinterpret_cast<char const*>(bytes.data() + body), size);
    else if (tag == 0) result.emplace_back();
    else {
      auto value = size ? be(bytes, body, size) : tag - 8;
      if (size && size < 8 && (value & (1ull << (size * 8 - 1)))) value |= ~0ull << (size * 8);
      result.push_back(std::to_string(std::bit_cast<std::int64_t>(value)));
    }
    body += size;
  }
  if (body != bytes.size()) invalid("metadata record length mismatch");
  return result;
}
std::string upper(std::string value) {
  for (char& c : value) c = std::toupper(static_cast<unsigned char>(c));
  return value;
}
struct Token {
  std::string text;
  bool quoted{};
  bool is(char const* value) const { return !quoted && upper(text) == value; }
};
// SQLite doubles a delimiter inside a quoted identifier or string.
std::vector<Token> tokens(std::string const& sql) {
  std::vector<Token> result;
  for (std::size_t i = 0; i < sql.size();) {
    auto c = sql[i++];
    if (std::isspace(static_cast<unsigned char>(c))) continue;
    Token word;
    if (c == '"' || c == '`' || c == '[' || c == '\'') {
      word.quoted = true;
      char close = c == '[' ? ']' : c;
      bool closed{};
      while (i < sql.size()) {
        char next = sql[i++];
        if (next == close) {
          if (i < sql.size() && sql[i] == close) { ++i; word.text += close; }
          else { closed = true; break; }
        } else word.text += next;
      }
      if (!closed) invalid("unterminated schema identifier");
    } else if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
      word.text += c;
      while (i < sql.size() && (std::isalnum(static_cast<unsigned char>(sql[i])) || sql[i] == '_')) word.text += sql[i++];
    } else word.text += c;
    result.push_back(std::move(word));
  }
  return result;
}
void schema(std::string const& sql, Plan& result) {
  auto words = tokens(sql);
  auto first = std::find_if(words.begin(), words.end(), [](auto const& word) { return word.is("("); });
  if (first == words.end()) invalid("missing table columns");
  std::vector<std::vector<Token>> columns(1);
  int depth = 1;
  auto it = first + 1;
  for (; it != words.end() && depth; ++it) {
    if (it->is("(")) ++depth;
    if (it->is(")")) --depth;
    if (!depth) break;
    if (it->is(",") && depth == 1) columns.emplace_back();
    else columns.back().push_back(*it);
  }
  if (depth) invalid("unclosed table schema");
  for (; it != words.end(); ++it)
    if (it->is("WITHOUT")) throw Error(Fault::unsupported, "WITHOUT ROWID table");
  std::string table_primary;
  std::vector<std::string> declarations;
  for (auto const& column : columns) {
    if (column.size() < 2) invalid("incomplete column declaration");
    std::size_t constraint = column[0].is("CONSTRAINT") && column.size() > 2 ? 2 : 0;
    auto const& keyword = column[constraint];
    if (keyword.is("PRIMARY") && constraint + 4 < column.size() && column[constraint + 1].is("KEY") && column[constraint + 2].is("(")) {
      if (!column[constraint + 4].is(")")) throw Error(Fault::unsupported, "composite primary key");
      table_primary = column[constraint + 3].text;
      continue;
    }
    if ((keyword.is("CHECK") || keyword.is("UNIQUE")) && constraint + 1 < column.size() && column[constraint + 1].is("(")) continue;
    if (keyword.is("FOREIGN") && constraint + 1 < column.size() && column[constraint + 1].is("KEY")) continue;
    bool primary{};
    for (std::size_t i = 2; i < column.size(); ++i) {
      auto const& word = column[i];
      if ((word.is("GENERATED") || word.is("AS")) && i + 1 < column.size() && (column[i + 1].is("ALWAYS") || column[i + 1].is("("))) throw Error(Fault::unsupported, "generated column");
      if (word.is("PRIMARY") && i + 1 < column.size() && column[i + 1].is("KEY")) primary = true;
      if (word.is("DESC") && primary) throw Error(Fault::unsupported, "descending primary key");
    }
    if (primary && upper(column[1].text) == "INTEGER") result.primary_key = result.names.size();
    result.names.push_back(column[0].text);
    auto type = upper(column[1].text);
    declarations.push_back(type);
    result.types.push_back(type.find("INT") != type.npos || type == "BOOLEAN" ? 1 :
        type.find("REAL") != type.npos || type.find("DOUB") != type.npos || type.find("FLOA") != type.npos ? 2 :
        type.find("CHAR") != type.npos || type.find("CLOB") != type.npos || type == "TEXT" || type == "DATE" || type == "DATETIME" ? 3 :
        type == "BLOB" ? 4 : 0);
  }
  if (!table_primary.empty()) {
    auto column = std::find(result.names.begin(), result.names.end(), table_primary);
    if (column == result.names.end()) invalid("primary key column absent");
    auto index = column - result.names.begin();
    if (declarations[index] == "INTEGER") result.primary_key = index;
  }
  if (result.primary_key < 0) throw Error(Fault::unsupported, "feature table needs an INTEGER PRIMARY KEY rowid alias");
}
}
File::File(std::string path) : path_(std::move(path)) {
  fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd_ < 0) invalid("cannot open GeoPackage");
  try {
    if (fstat(fd_, &identity_) || !S_ISREG(identity_.st_mode)) invalid("not a regular GeoPackage");
    unchanged();
    auto header = read(0, 100);
    if (std::memcmp(header.data(), "SQLite format 3\0", 16)) invalid("invalid SQLite signature");
    page_size_ = be(header, 16, 2);
    if (page_size_ == 1) page_size_ = 65536;
    if (page_size_ < 512 || page_size_ > 65536 || !std::has_single_bit(page_size_)) invalid("invalid SQLite page size");
    usable_ = page_size_ - header[20];
    if (usable_ < 480 || identity_.st_size % page_size_) invalid("truncated SQLite pages");
    auto pages = identity_.st_size / page_size_;
    if (!pages || pages > UINT32_MAX) invalid("invalid SQLite file length");
    page_count_ = pages;
    if (header[18] != 1 || header[19] != 1) throw Error(Fault::unsupported, "WAL format is outside clean-file contract");
    if (be(header, 28, 4) != page_count_ || be(header, 24, 4) != be(header, 92, 4)) invalid("inconsistent SQLite header");
    if (be(header, 56, 4) != 1) throw Error(Fault::unsupported, "only UTF-8 databases are supported");
    if (be(header, 68, 4) != 0x47504b47) invalid("not a GeoPackage application identifier");
  } catch (...) { ::close(fd_); fd_ = -1; throw; }
}
File::~File() { if (fd_ >= 0) ::close(fd_); }
void File::unchanged() const {
  for (auto suffix : {"-wal", "-shm", "-journal"}) {
    struct stat side{};
    if (!lstat((path_ + suffix).c_str(), &side) || errno != ENOENT)
      throw Error(Fault::changed, "SQLite sidecar state is not clean");
  }
  struct stat current{}, named{};
  if (fstat(fd_, &current) || stat(path_.c_str(), &named)) throw Error(Fault::changed, "GeoPackage disappeared");
  auto equal = [&](struct stat const& s) {
    return s.st_dev == identity_.st_dev && s.st_ino == identity_.st_ino && s.st_size == identity_.st_size &&
      s.st_mtim.tv_sec == identity_.st_mtim.tv_sec && s.st_mtim.tv_nsec == identity_.st_mtim.tv_nsec &&
      s.st_ctim.tv_sec == identity_.st_ctim.tv_sec && s.st_ctim.tv_nsec == identity_.st_ctim.tv_nsec;
  };
  if (!equal(current) || !equal(named)) throw Error(Fault::changed, "GeoPackage changed during direct read");
}
std::vector<std::uint8_t> File::read(std::uint64_t offset, std::uint64_t count) {
  if (offset > static_cast<std::uint64_t>(identity_.st_size) || count > identity_.st_size - offset) invalid("file span out of bounds");
  std::vector<std::uint8_t> bytes(count);
  std::size_t done{};
  while (done < count) {
    auto n = pread(fd_, bytes.data() + done, count - done, offset + done);
    if (n <= 0) invalid("short page read");
    done += n;
  }
  planning_bytes_ += count;
  return bytes;
}
std::vector<Row> File::table(std::uint32_t root, std::vector<Piece>& pieces) {
  std::vector<Row> rows;
  std::vector<std::uint32_t> pending{root};
  std::set<std::uint32_t> visited;
  std::vector<std::pair<std::size_t, std::size_t>> extents;
  std::uint64_t destination{};
  while (!pending.empty()) {
    auto page = pending.back(); pending.pop_back();
    if (!page || page > page_count_ || !visited.insert(page).second) invalid("cyclic, shared or out-of-range SQLite page");
    auto bytes = read(std::uint64_t(page - 1) * page_size_, usable_);
    std::size_t header = page == 1 ? 100 : 0;
    auto kind = be(bytes, header, 1), count = be(bytes, header + 3, 2);
    if (kind != 5 && kind != 13) throw Error(Fault::unsupported, "not a rowid table B-tree");
    auto cell_begin = header + (kind == 5 ? 12 : 8);
    auto content = be(bytes, header + 5, 2);
    if (!content && page_size_ == 65536) content = 65536;
    if (cell_begin + count * 2 > content || content > usable_) invalid("invalid B-tree cell directory");
    std::vector<std::uint32_t> children;
    extents.clear();
    extents.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      std::size_t at = be(bytes, cell_begin + 2 * i, 2);
      if (at < content || at >= usable_) invalid("cell offset out of bounds");
      auto cell = at;
      if (kind == 5) {
        children.push_back(be(bytes, at, 4));
        at += 4;
        varint(bytes, at);
        extents.emplace_back(cell, at);
        continue;
      }
      auto payload = varint(bytes, at);
      auto id = std::bit_cast<std::int64_t>(varint(bytes, at));
      if (payload > INT32_MAX) throw Error(Fault::unsupported, "record exceeds SQLite payload bound");
      auto local = payload;
      if (payload > usable_ - 35) {
        auto minimum = ((usable_ - 12) * 32 / 255) - 23;
        local = minimum + (payload - minimum) % (usable_ - 4);
        if (local > usable_ - 35) local = minimum;
      }
      if (at > usable_ || local + (local < payload ? 4 : 0) > usable_ - at) invalid("cell payload outside page");
      extents.emplace_back(cell, at + local + (local < payload ? 4 : 0));
      rows.push_back({destination, payload, id});
      pieces.push_back({std::uint64_t(page - 1) * page_size_ + at, destination, local});
      destination += local;
      std::uint32_t overflow = local < payload ? be(bytes, at + local, 4) : 0;
      auto remaining = payload - local;
      while (remaining) {
        if (!overflow || overflow > page_count_ || !visited.insert(overflow).second) invalid("cyclic, shared or out-of-range overflow chain");
        auto next = read(std::uint64_t(overflow - 1) * page_size_, 4);
        auto size = std::min<std::uint64_t>(remaining, usable_ - 4);
        pieces.push_back({std::uint64_t(overflow - 1) * page_size_ + 4, destination, size});
        destination += size;
        remaining -= size;
        overflow = be(next, 0, 4);
      }
      if (overflow) invalid("overflow chain exceeds payload length");
    }
    // The cell pointer array follows key order; cell bodies may lie in any physical
    // order, and writers that append in key order place them in descending order.
    if (!std::is_sorted(extents.begin(), extents.end())) {
      std::reverse(extents.begin(), extents.end());
      if (!std::is_sorted(extents.begin(), extents.end())) std::sort(extents.begin(), extents.end());
    }
    for (std::size_t i = 1; i < extents.size(); ++i)
      if (extents[i].first < extents[i - 1].second) invalid("overlapping B-tree cells");
    if (kind == 5) {
      children.push_back(be(bytes, header + 8, 4));
      pending.insert(pending.end(), children.rbegin(), children.rend());
    }
  }
  for (std::size_t i = 1; i < rows.size(); ++i)
    if (rows[i - 1].id >= rows[i].id) invalid("unordered or duplicate rowids");
  return rows;
}
std::vector<std::vector<std::string>> File::metadata(std::uint32_t root, int rowid_column) {
  std::vector<Piece> pieces;
  auto rows = table(root, pieces);
  std::vector<std::uint8_t> payload(rows.empty() ? 0 : rows.back().offset + rows.back().bytes);
  for (auto const& piece : pieces) {
    auto bytes = read(piece.source, piece.bytes);
    std::copy(bytes.begin(), bytes.end(), payload.begin() + piece.destination);
  }
  std::vector<std::vector<std::string>> values;
  for (auto const& row : rows) {
    auto value = record(std::span(payload).subspan(row.offset, row.bytes));
    if (rowid_column >= 0) {
      if (std::size_t(rowid_column) >= value.size()) invalid("metadata rowid column absent");
      value[rowid_column] = std::to_string(row.id);
    }
    values.push_back(std::move(value));
  }
  return values;
}
Plan File::plan(std::string const& layer) {
  unchanged();
  auto catalog = metadata(1);
  auto find = [&](std::string const& name) -> std::vector<std::string> const& {
    for (auto const& row : catalog) if (row.size() == 5 && row[0] == "table" && row[1] == name) return row;
    throw Error(Fault::invalid, "absent GeoPackage table " + name);
  };
  auto const& feature = find(layer);
  Plan result;
  result.page_size = page_size_;
  schema(feature[4], result);
  for (auto const& row : metadata(std::stoul(find("gpkg_geometry_columns")[3]))) {
    if (row.size() != 6 || row[0] != layer) continue;
    if (result.geometry >= 0) invalid("multiple geometry columns");
    auto at = std::find(result.names.begin(), result.names.end(), row[1]);
    if (at == result.names.end()) invalid("geometry column absent from schema");
    result.geometry = at - result.names.begin();
    result.srid = std::stoi(row[3]);
    std::vector<std::string> families{"POINT", "LINESTRING", "POLYGON", "MULTIPOINT", "MULTILINESTRING", "MULTIPOLYGON"};
    auto family = std::find(families.begin(), families.end(), upper(row[2]));
    if (upper(row[2]) == "GEOMETRY") result.families = 63;
    else if (family != families.end()) result.families = 1u << (family - families.begin());
    auto z = std::stoi(row[4]), m = std::stoi(row[5]);
    if (z < 0 || z > 2 || m < 0 || m > 2) invalid("invalid GeoPackage axes metadata");
    result.axes = 0;
    for (int has_z = 0; has_z <= 1; ++has_z) for (int has_m = 0; has_m <= 1; ++has_m)
      if ((z == 2 || z == has_z) && (m == 2 || m == has_m)) result.axes |= 1u << (has_z + 2 * has_m);
  }
  if (result.geometry < 0) invalid("selected table is not a feature layer");
  bool listed{};
  for (auto const& row : metadata(std::stoul(find("gpkg_contents")[3])))
    if (row.size() >= 10 && row[0] == layer && row[1] == "features" && row[9] == std::to_string(result.srid)) listed = true;
  if (!listed) invalid("feature layer contents or CRS metadata disagree");
  for (auto const& row : metadata(std::stoul(find("gpkg_spatial_ref_sys")[3]), 1))
    if (row.size() >= 6 && row[1] == std::to_string(result.srid)) {
      result.crs = row[4];
      result.crs_defined = result.srid != 0 && result.srid != -1 && upper(row[4]) != "UNDEFINED";
      if (result.crs_defined && upper(row[2]) == "EPSG") {
        auto code = std::stoll(row[3]);
        if (code > 0 && code <= 999999) result.authority_srid = code;
      }
    }
  if (result.crs.empty()) invalid("source CRS metadata absent");
  result.rows = table(std::stoul(feature[3]), result.pieces);
  result.payload_bytes = result.rows.empty() ? 0 : result.rows.back().offset + result.rows.back().bytes;
  std::set<std::uint32_t> pages;
  for (auto const& piece : result.pieces) pages.insert(piece.source / page_size_);
  result.pages.assign(pages.begin(), pages.end());
  for (auto& piece : result.pieces) {
    if (piece.source % page_size_ == 4) ++result.overflow_pages;
    auto page = std::lower_bound(result.pages.begin(), result.pages.end(), piece.source / page_size_) - result.pages.begin();
    piece.source = page * page_size_ + piece.source % page_size_;
  }
  result.planning_bytes = planning_bytes_;
  unchanged();
  return result;
}
}
