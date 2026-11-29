// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_catalog.hpp"

#include "api_boundary.hpp"
#include "dbf_format.hpp"
#include "identity.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cugeo::geometry::cudf::detail::filegdb {
namespace {
[[noreturn]] void io(char const* message) { throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, message); }
[[noreturn]] void capability(char const* message) {
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, message);
}
std::optional<std::string_view> xml_child(std::string_view document, std::string_view name) {
  std::vector<std::string_view> parents;
  auto selected = document.npos;
  for (std::size_t at = 0; (at = document.find('<', at)) != document.npos;) {
    auto const start = at++;
    if (document.substr(at, 3) == "!--") {
      auto end = document.find("-->", at + 3);
      if (end == document.npos) return std::nullopt;
      at = end + 3;
      continue;
    }
    if (document.substr(at, 8) == "![CDATA[") {
      auto end = document.find("]]>", at + 8);
      if (end == document.npos) return std::nullopt;
      at = end + 3;
      continue;
    }
    if (at == document.size() || document[at] == '!') return std::nullopt;
    if (document[at] == '?') {
      auto end = document.find("?>", at + 1);
      if (end == document.npos) return std::nullopt;
      at = end + 2;
      continue;
    }
    bool const closing = document[at] == '/';
    if (closing) ++at;
    auto end_name = document.find_first_of(" \t\r\n/>", at);
    if (end_name == document.npos || end_name == at) return std::nullopt;
    auto const tag = document.substr(at, end_name - at);
    at = end_name;
    char quote{};
    for (; at < document.size(); ++at) {
      auto c = document[at];
      if (quote) { if (c == quote) quote = 0; }
      else if (c == '\'' || c == '"') quote = c;
      else if (c == '>') break;
    }
    if (at == document.size()) return std::nullopt;
    bool const empty = document[at - 1] == '/';
    ++at;
    if (closing) {
      if (parents.empty() || parents.back() != tag) return std::nullopt;
      if (parents.size() == 2 && selected != document.npos)
        return document.substr(selected, at - selected);
      parents.pop_back();
      if (parents.empty()) return std::nullopt;
    } else {
      if (parents.size() == 1 && tag == name) {
        if (empty) return document.substr(start, at - start);
        selected = start;
      }
      if (!empty) parents.push_back(tag);
    }
  }
  return std::nullopt;
}
struct Stamp final {
  std::uint64_t device{}, inode{}, bytes{};
  std::int64_t modified_seconds{}, modified_nanoseconds{}, changed_seconds{}, changed_nanoseconds{};
  bool operator==(Stamp const&) const = default;
};
Stamp stamp(struct stat const& s) {
  if (s.st_size < 0)
    io("FileGDB negative component size");
  return {static_cast<std::uint64_t>(s.st_dev),
          static_cast<std::uint64_t>(s.st_ino),
          static_cast<std::uint64_t>(s.st_size),
          s.st_mtim.tv_sec,
          s.st_mtim.tv_nsec,
          s.st_ctim.tv_sec,
          s.st_ctim.tv_nsec};
}
struct Descriptor final {
  int fd{-1};
  Descriptor() = default;
  Descriptor(Descriptor const&) = delete;
  Descriptor& operator=(Descriptor const&) = delete;
  ~Descriptor() {
    if (fd >= 0)
      ::close(fd);
  }
};
struct Directory final {
  Descriptor held;
  std::string path;
  std::uint64_t device{}, inode{};
  explicit Directory(std::string const& p) {
    std::error_code error;
    path = std::filesystem::absolute(p, error).string();
    if (error)
      io("resolve FileGDB directory path");
    held.fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    struct stat s {};
    if (held.fd < 0 || ::fstat(held.fd, &s) != 0)
      io("open FileGDB directory");
    device = static_cast<std::uint64_t>(s.st_dev);
    inode = static_cast<std::uint64_t>(s.st_ino);
  }
  void check() const {
    struct stat s {};
    if (::stat(path.c_str(), &s) != 0 || !S_ISDIR(s.st_mode) ||
        static_cast<std::uint64_t>(s.st_dev) != device ||
        static_cast<std::uint64_t>(s.st_ino) != inode)
      io("FileGDB directory identity changed");
  }
};
struct Component final {
  std::shared_ptr<Directory> directory;
  Descriptor held;
  std::string name;
  Stamp identity;
  Component(std::shared_ptr<Directory> dir, std::string filename)
      : directory(std::move(dir)), name(std::move(filename)) {
    held.fd =
        ::openat(directory->held.fd, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct stat s {};
    if (held.fd < 0 || ::fstat(held.fd, &s) != 0 || !S_ISREG(s.st_mode))
      io("open FileGDB component");
    identity = stamp(s);
    check();
  }
  void check() const {
    directory->check();
    struct stat s {
    }, named{};
    if (::fstat(held.fd, &s) != 0 ||
        ::fstatat(directory->held.fd, name.c_str(), &named, AT_SYMLINK_NOFOLLOW) != 0 ||
        !S_ISREG(named.st_mode) || stamp(s) != identity || stamp(named) != identity)
      io("FileGDB component identity changed");
  }
  void read(std::uint64_t offset, std::span<std::uint8_t> out) const {
    if (offset > identity.bytes || out.size() > identity.bytes - offset)
      io("FileGDB component read outside file");
    std::size_t done{};
    while (done < out.size()) {
      auto n =
          ::pread(held.fd, out.data() + done,
                  std::min<std::size_t>(out.size() - done, std::numeric_limits<ssize_t>::max()),
                  static_cast<off_t>(offset + done));
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        io("FileGDB short component read");
      done += static_cast<std::size_t>(n);
    }
  }
  std::vector<std::uint8_t> bytes(std::uint64_t offset, std::uint64_t count) const {
    if (offset > identity.bytes || count > identity.bytes - offset ||
        count > std::numeric_limits<std::size_t>::max())
      io("FileGDB component span outside file");
    std::vector<std::uint8_t> out(static_cast<std::size_t>(count));
    read(offset, out);
    return out;
  }
};
std::uint64_t integer(std::span<std::uint8_t const> bytes) {
  if (bytes.size() > 8)
    io("FileGDB metadata integer width exceeds 8 bytes");
  std::uint64_t v{};
  for (std::size_t i = 0; i < bytes.size(); ++i)
    v |= std::uint64_t{bytes[i]} << (8 * i);
  return v;
}
std::string physical(std::uint32_t id, char const* extension) {
  std::array<char, 40> name{};
  std::snprintf(name.data(), name.size(), "a%08x.%s", id, extension);
  return name.data();
}
struct Table final {
  Component table, index;
  Schema schema;
  std::vector<RowSpan> rows;
  Table(std::shared_ptr<Directory> dir, std::uint32_t id)
      : table(dir, physical(id, "gdbtable")), index(dir, physical(id, "gdbtablx")) {
    auto header = parse_table_header(table.bytes(0, 40), table.identity.bytes);
    auto count = integer(table.bytes(header.descriptor_offset, 4));
    if (count > header.maximum_buffer)
      io("FileGDB descriptor exceeds declared buffer width");
    schema = parse_schema(header, table.bytes(header.descriptor_offset, count + 4));
    rows = parse_index(schema, index.bytes(0, index.identity.bytes),
                       [&](auto at, auto out) { table.read(at, out); });
    check();
  }
  void check() const {
    table.check();
    index.check();
  }
};
struct Cell final {
  bool null{};
  std::span<std::uint8_t const> bytes;
};
std::vector<Cell> metadata_row(Schema const& schema, std::span<std::uint8_t const> row) {
  std::size_t at = (schema.nullable_fields + 7) / 8;
  if (at > row.size())
    io("FileGDB truncated metadata null mask");
  auto take = [&](std::uint64_t n) {
    if (n > row.size() - at)
      io("FileGDB truncated catalog field");
    auto result = row.subspan(at, static_cast<std::size_t>(n));
    at += static_cast<std::size_t>(n);
    return result;
  };
  std::vector<Cell> cells;
  for (auto const& f : schema.fields) {
    bool null = f.null_bit && (row[*f.null_bit / 8] & (1u << (*f.null_bit % 8)));
    if (null || f.type == FieldType::ObjectID) {
      cells.push_back({null, {}});
      continue;
    }
    std::uint64_t n{};
    switch (f.type) {
    case FieldType::String:
    case FieldType::Geometry:
    case FieldType::Binary:
    case FieldType::Xml: {
      for (unsigned shift = 0;; shift += 7) {
        auto byte = take(1)[0];
        if (shift == 28 && byte > 15)
          io("FileGDB catalog variable field length overflow");
        n |= std::uint64_t{byte & 127u} << shift;
        if (!(byte & 128))
          break;
      }
      break;
    }
    case FieldType::Guid:
    case FieldType::GlobalID:
      n = 16;
      break;
    case FieldType::Raster:
      capability("FileGDB raster catalog metadata payload");
    default:
      n = f.width;
      break;
    }
    cells.push_back({false, take(n)});
  }
  if (at != row.size())
    io("FileGDB unexplained catalog record bytes");
  return cells;
}
std::size_t column(Schema const& schema, std::string_view name, FieldType type) {
  auto found = std::find_if(schema.fields.begin(), schema.fields.end(),
                            [&](auto const& f) { return f.name == name; });
  if (found == schema.fields.end() || found->type != type)
    io("FileGDB malformed catalog schema");
  return static_cast<std::size_t>(found - schema.fields.begin());
}
std::optional<std::string> string(Cell const& cell, Schema const& schema) {
  if (cell.null)
    return std::nullopt;
  try {
    auto const b = cell.bytes;
    auto result = schema.strings_utf8()
                      ? dbf::transcode({reinterpret_cast<char const*>(b.data()), b.size()},
                                       CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8)
                      : decode_utf16(b);
    if (result.find('\0') != std::string::npos)
      return std::nullopt;
    return result;
  } catch (StatusError const& error) {
    if (error.status() != CUGEO_GEOMETRY_CUDF_IO_ERROR)
      throw;
    return std::nullopt;
  }
}
std::string guid(Cell const& cell) {
  if (cell.null || cell.bytes.size() != 16)
    io("FileGDB invalid catalog type UUID");
  auto b = cell.bytes;
  std::array<char, 40> out{};
  std::snprintf(out.data(), out.size(),
                "{%02X%02X%02X%02X-%02X%02X-%02X%02X-%02X%02X-%02X%02X%02X%02X%02X%02X}", b[3],
                b[2], b[1], b[0], b[5], b[4], b[7], b[6], b[8], b[9], b[10], b[11], b[12], b[13],
                b[14], b[15]);
  return out.data();
}
}

struct CatalogState final {
  std::shared_ptr<Directory> directory;
  std::shared_ptr<Table> system, items_table;
  std::vector<CatalogTable> tables;
  std::vector<CatalogItem> items;
  explicit CatalogState(std::string path)
      : directory(std::make_shared<Directory>(std::move(path))),
        system(std::make_shared<Table>(directory, 1)) {
    auto name = column(system->schema, "Name", FieldType::String);
    auto format = column(system->schema, "FileFormat", FieldType::Int32);
    for (auto const& row : system->rows) {
      auto bytes = system->table.bytes(row.offset, row.bytes);
      auto cells = metadata_row(system->schema, bytes);
      if (cells[format].null || cells[format].bytes.size() != 4)
        io("FileGDB invalid catalog format value");
      tables.push_back(
          {row.object_id, string(cells[name], system->schema),
           std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(integer(cells[format].bytes)))});
    }
    std::vector<CatalogTable const*> selected;
    for (auto const& t : tables)
      if (t.name && *t.name == "GDB_Items")
        selected.push_back(&t);
    if (selected.size() != 1)
      io("FileGDB missing or ambiguous items catalog table");
    if (selected.front()->format != 0)
      capability("FileGDB unsupported items catalog storage");
    items_table = std::make_shared<Table>(directory, selected.front()->object_id);
    auto const& schema = items_table->schema;
    name = column(schema, "Name", FieldType::String);
    auto path_column = column(schema, "Path", FieldType::String);
    auto type = column(schema, "Type", FieldType::Guid);
    for (auto const& row : items_table->rows) {
      auto bytes = items_table->table.bytes(row.offset, row.bytes);
      auto cells = metadata_row(schema, bytes);
      auto path_value = string(cells[path_column], schema);
      items.push_back(
          {row.object_id, string(cells[name], schema), std::move(path_value), guid(cells[type])});
    }
    check();
  }
  void check() const {
    system->check();
    items_table->check();
  }
};
struct BindingState final {
  std::shared_ptr<CatalogState> catalog;
  std::shared_ptr<Table> table;
  CatalogItem item;
  cugeo_geometry_cudf_identity schema_id{next_identity()}, row_id{next_identity()}, geometry_id{},
      cache_id{next_identity()};
};
std::string CatalogItem::feature_dataset() const try {
  if (!path)
    return {};
  auto pos = path->rfind('\\');
  return pos == std::string::npos || pos == 0 ? std::string{} : path->substr(1, pos - 1);
} catch (HostAllocationFailed const&) {
  throw;
} catch (std::bad_alloc const&) {
  throw HostAllocationFailed("FileGDB hierarchy allocation failed");
}
Catalog::Catalog(std::string_view directory) try
    : state_(std::make_shared<CatalogState>(std::string(directory))) {
} catch (HostAllocationFailed const&) {
  throw;
} catch (std::bad_alloc const&) {
  throw HostAllocationFailed("FileGDB catalog allocation failed");
}
std::vector<CatalogTable> const& Catalog::tables() const noexcept { return state_->tables; }
std::vector<CatalogItem> const& Catalog::items() const noexcept { return state_->items; }
void Catalog::check_unchanged() const { state_->check(); }
Binding Catalog::bind(std::string_view name) const try {
  if (name.empty())
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB requires an explicit logical layer name");
  state_->check();
  std::vector<CatalogItem const*> items;
  std::vector<CatalogTable const*> tables;
  for (auto const& item : state_->items)
    if (item.name && *item.name == name)
      items.push_back(&item);
  for (auto const& table : state_->tables)
    if (table.name && *table.name == name)
      tables.push_back(&table);
  if (items.size() != 1 || tables.size() > 1)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB logical layer is absent or ambiguous");
  auto const& item = *items.front();
  if (item.type != "{70737809-852C-4A03-9E22-2CECEA5B9BFA}" &&
      item.type != "{CD06BC3B-789D-4C51-AAFA-A467912B8965}")
    capability("FileGDB selected catalog item is not a vector or nonspatial table");
  if (!item.path || item.path->empty() || item.path->front() != '\\' ||
      item.path->find("\\\\") != std::string::npos)
    io("FileGDB unusable selected catalog path");
  auto const leaf = item.path->rfind('\\');
  if (leaf == std::string::npos || item.path->substr(leaf + 1) != *item.name)
    io("FileGDB logical layer name disagrees with its catalog path");
  if (leaf > 0) {
    auto parent = item.path->substr(0, leaf);
    auto count =
        std::count_if(state_->items.begin(), state_->items.end(), [&](auto const& candidate) {
          return candidate.path && *candidate.path == parent &&
                 candidate.type == "{74737149-DCB5-4257-8904-B9724E32A530}";
        });
    if (count != 1)
      io("FileGDB missing or ambiguous feature dataset parent");
    auto found =
        std::find_if(state_->items.begin(), state_->items.end(), [&](auto const& candidate) {
          return candidate.path && *candidate.path == parent &&
                 candidate.type == "{74737149-DCB5-4257-8904-B9724E32A530}";
        });
    auto parent_leaf = parent.rfind('\\');
    if (!found->name || parent.find("\\\\") != std::string::npos ||
        parent.substr(parent_leaf + 1) != *found->name)
      io("FileGDB unusable selected feature dataset parent name");
  }
  if (tables.empty())
    io("FileGDB logical layer has no physical catalog table");
  if (tables.front()->format != 0)
    capability("FileGDB selected storage format is unsupported");
  auto result = std::make_shared<BindingState>();
  result->catalog = state_;
  result->item = item;
  result->table = std::make_shared<Table>(state_->directory, tables.front()->object_id);
  if (result->table->schema.geometry_type() != 0)
    result->geometry_id = next_identity();
  Binding binding(std::move(result));
  binding.check_unchanged();
  return binding;
} catch (HostAllocationFailed const&) {
  throw;
} catch (std::bad_alloc const&) {
  throw HostAllocationFailed("FileGDB binding allocation failed");
}
Schema const& Binding::schema() const noexcept { return state_->table->schema; }
std::vector<RowSpan> const& Binding::rows() const noexcept { return state_->table->rows; }
CatalogItem const& Binding::item() const noexcept { return state_->item; }
cugeo_geometry_cudf_identity Binding::schema_identity() const noexcept { return state_->schema_id; }
cugeo_geometry_cudf_identity Binding::row_identity() const noexcept { return state_->row_id; }
cugeo_geometry_cudf_identity Binding::geometry_identity() const noexcept { return state_->geometry_id; }
cugeo_geometry_cudf_identity Binding::cache_identity() const noexcept { return state_->cache_id; }
int Binding::table_descriptor() const noexcept { return state_->table->table.held.fd; }
std::optional<std::int32_t> Binding::wkid() const try {
  auto const& items = *state_->catalog->items_table;
  auto ordinal = column(items.schema, "Definition", FieldType::Xml);
  auto row = std::find_if(items.rows.begin(), items.rows.end(), [&](auto const& value) {
    return value.object_id == state_->item.object_id;
  });
  if (row == items.rows.end()) io("FileGDB selected catalog record is absent");
  auto bytes = items.table.bytes(row->offset, row->bytes);
  auto cells = metadata_row(items.schema, bytes);
  if (cells[ordinal].null) return std::nullopt;
  auto xml = cells[ordinal].bytes;
  auto document = dbf::transcode({reinterpret_cast<char const*>(xml.data()), xml.size()},
                                CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8);
  auto spatial_reference = xml_child(document, "SpatialReference");
  if (!spatial_reference) return std::nullopt;
  for (auto name : {"LatestWKID", "WKID"}) {
    auto element = xml_child(*spatial_reference, name);
    if (!element) continue;
    auto begin = element->find('>');
    auto end = element->rfind('<');
    if (begin == element->npos || end <= begin) continue;
    auto value = element->substr(begin + 1, end - begin - 1);
    auto first = value.find_first_not_of(" \t\r\n");
    if (first == value.npos) continue;
    value = value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
    std::int32_t id{};
    auto parsed = std::from_chars(value.data(), value.data() + value.size(), id);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
      io("FileGDB invalid selected spatial reference identifier");
    if (id > 0) return id;
  }
  return std::nullopt;
} catch (HostAllocationFailed const&) {
  throw;
} catch (std::bad_alloc const&) {
  throw HostAllocationFailed("FileGDB CRS metadata allocation failed");
}
void Binding::check_unchanged() const {
  state_->catalog->check();
  state_->table->check();
}

}
