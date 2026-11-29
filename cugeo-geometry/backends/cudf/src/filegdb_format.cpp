// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_format.hpp"

#include "api_boundary.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace cugeo::geometry::cudf::detail::filegdb {
namespace {

[[noreturn]] void corrupt(char const* message) { throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, message); }
[[noreturn]] void unsupported(char const* message) {
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, message);
}

class Cursor final {
public:
  explicit Cursor(std::span<std::uint8_t const> bytes) : bytes_(bytes) {}
  std::size_t remaining() const noexcept { return bytes_.size() - at_; }
  std::span<std::uint8_t const> take(std::uint64_t count) {
    if (count > remaining())
      corrupt("FileGDB metadata span exceeds its section");
    auto result = bytes_.subspan(at_, static_cast<std::size_t>(count));
    at_ += static_cast<std::size_t>(count);
    return result;
  }
  std::uint64_t integer(unsigned width) {
    auto b = take(width);
    std::uint64_t v{};
    for (unsigned i = 0; i < width; ++i)
      v |= std::uint64_t{b[i]} << (8 * i);
    return v;
  }
  double real() { return std::bit_cast<double>(integer(8)); }
  std::uint32_t varuint() {
    std::uint32_t v{};
    for (unsigned i = 0; i < 5; ++i) {
      auto b = integer(1);
      if (i == 4 && b > 15)
        corrupt("FileGDB default length overflows uint32");
      v |= static_cast<std::uint32_t>(b & 127) << (7 * i);
      if (!(b & 128))
        return v;
    }
    corrupt("FileGDB unterminated default length");
  }
  std::string utf16(std::uint64_t bytes) {
    if (bytes % 2)
      corrupt("FileGDB UTF-16 byte length is odd");
    Cursor text(take(bytes));
    std::string out;
    while (text.remaining()) {
      auto scalar = text.integer(2);
      if (scalar >= 0xd800 && scalar <= 0xdbff) {
        auto low = text.integer(2);
        if (low < 0xdc00 || low > 0xdfff)
          corrupt("FileGDB invalid UTF-16 surrogate");
        scalar = 0x10000 + ((scalar - 0xd800) << 10) + low - 0xdc00;
      } else if (scalar >= 0xdc00 && scalar <= 0xdfff) {
        corrupt("FileGDB unpaired UTF-16 surrogate");
      }
      if (scalar == 0)
        corrupt("FileGDB metadata contains a NUL character");
      if (scalar < 0x80)
        out.push_back(static_cast<char>(scalar));
      else {
        unsigned n = scalar < 0x800 ? 2 : scalar < 0x10000 ? 3 : 4;
        out.push_back(static_cast<char>((0xffu << (8 - n)) | (scalar >> (6 * (n - 1)))));
        for (unsigned i = n - 1; i > 0; --i)
          out.push_back(static_cast<char>(0x80 | ((scalar >> (6 * (i - 1))) & 63)));
      }
    }
    return out;
  }
  std::string name() { return utf16(integer(1) * 2); }

private:
  std::span<std::uint8_t const> bytes_;
  std::size_t at_{};
};

void finite(double value) {
  if (!std::isfinite(value))
    corrupt("FileGDB coordinate grid is not finite");
}
void scale(double value) {
  finite(value);
  if (value <= 0)
    corrupt("FileGDB coordinate scale is not positive");
}
void tolerance(double value) {
  finite(value);
  if (value < 0)
    corrupt("FileGDB coordinate tolerance is negative");
}

Geometry geometry(Cursor& c, Schema const& schema, bool raster) {
  Geometry g;
  g.crs_wkt = c.utf16(c.integer(2));
  g.crs_known = !g.crs_wkt.empty() && g.crs_wkt != "{B286C06B-0879-11D2-AACA-00C04FA33C20}";
  auto const flags = c.integer(1);
  if (flags & ~7u)
    unsupported("FileGDB unknown coordinate grid flags");
  if (!raster && !(flags & 1))
    unsupported("FileGDB geometry without high precision grid");
  auto& grid = g.grid;
  if (!raster || flags) {
    grid.x_origin = c.real();
    finite(grid.x_origin);
    grid.y_origin = c.real();
    finite(grid.y_origin);
    grid.xy_scale = c.real();
    scale(grid.xy_scale);
    // Grid flags describe stored quantization parameters, independently of
    // the layer's Z/M declaration (GDAL OpenFileGDB filegdbtable.cpp).
    if (flags & 2) {
      grid.m_origin = c.real();
      grid.m_scale = c.real();
    }
    if (flags & 4) {
      grid.z_origin = c.real();
      grid.z_scale = c.real();
    }
    grid.xy_tolerance = c.real();
    tolerance(grid.xy_tolerance);
    if (flags & 2)
      grid.m_tolerance = c.real();
    if (flags & 4)
      grid.z_tolerance = c.real();
    if (grid.m_origin) {
      finite(*grid.m_origin);
      scale(*grid.m_scale);
      tolerance(*grid.m_tolerance);
    }
    if (grid.z_origin) {
      finite(*grid.z_origin);
      scale(*grid.z_scale);
      tolerance(*grid.z_tolerance);
    }
    if (!raster && ((schema.has_z() && !grid.z_origin) || (schema.has_m() && !grid.m_origin)))
      corrupt("FileGDB declared axes have no coordinate grid");
  }
  if (!raster) {
    unsigned count = 4 + (schema.has_z() ? 2 : 0) + (schema.has_m() ? 2 : 0);
    for (unsigned i = 0; i < count; ++i)
      g.extent.push_back(c.real());
    if (c.integer(1) != 0)
      unsupported("FileGDB unknown spatial grid layout");
    auto n = c.integer(4);
    if (n < 1 || n > 3)
      corrupt("FileGDB spatial grid count outside 1..3");
    for (unsigned i = 0; i < n; ++i) {
      auto value = c.real();
      finite(value);
      if (value < 0)
        corrupt("FileGDB negative spatial grid size");
      g.spatial_grids.push_back(value);
    }
  }
  return g;
}

}

std::string decode_utf16(std::span<std::uint8_t const> bytes) try {
  Cursor c(bytes);
  return c.utf16(bytes.size());
} catch (HostAllocationFailed const&) {
  throw;
} catch (std::bad_alloc const&) {
  throw HostAllocationFailed("FileGDB UTF-16 metadata allocation failed");
}

TableHeader parse_table_header(std::span<std::uint8_t const> bytes, std::uint64_t file_bytes) {
  Cursor c(bytes);
  auto version = c.integer(4);
  if (version != 3)
    unsupported("FileGDB table version is not ordinary version 3");
  if (file_bytes < 40 || bytes.size() < 40)
    corrupt("FileGDB truncated table header");
  TableHeader h;
  h.live_rows = static_cast<std::uint32_t>(c.integer(4));
  h.maximum_buffer = static_cast<std::uint32_t>(c.integer(4));
  if (h.live_rows > std::numeric_limits<std::int32_t>::max())
    corrupt("FileGDB negative live row count");
  if (c.integer(4) != 5)
    unsupported("FileGDB unknown table header layout");
  c.take(8);
  h.file_bytes = c.integer(8);
  h.descriptor_offset = c.integer(8);
  if (h.file_bytes != file_bytes || h.descriptor_offset < 40 || h.descriptor_offset > file_bytes ||
      file_bytes - h.descriptor_offset < 14)
    corrupt("FileGDB invalid file size or descriptor offset");
  return h;
}

Schema parse_schema(TableHeader const& table, std::span<std::uint8_t const> descriptor) try {
  Cursor outer(descriptor);
  auto length = outer.integer(4);
  if (table.descriptor_offset > table.file_bytes ||
      table.file_bytes - table.descriptor_offset < 4 ||
      length > table.file_bytes - table.descriptor_offset - 4 || length < 10 ||
      length > table.maximum_buffer)
    corrupt("FileGDB invalid descriptor length");
  Cursor c(outer.take(length));
  if (outer.remaining())
    corrupt("FileGDB descriptor has trailing bytes");
  Schema s;
  s.table = table;
  s.descriptor_end = table.descriptor_offset + 4 + length;
  s.descriptor_version = static_cast<std::uint32_t>(c.integer(4));
  if (s.descriptor_version != 4)
    unsupported("FileGDB field descriptor version is not version 4");
  s.layer_flags = static_cast<std::uint32_t>(c.integer(4));
  if (s.layer_flags & ~0xc00007ffu)
    unsupported("FileGDB unknown layer flags");
  if (s.geometry_type() > 22)
    unsupported("FileGDB unknown geometry family");
  auto const fields = c.integer(2);
  if (fields > c.remaining() / 5)
    corrupt("FileGDB field count exceeds descriptor span");
  std::unordered_set<std::string> names;
  bool objectid{}, geom{};
  for (unsigned i = 0; i < fields; ++i) {
    Field f;
    f.name = c.name();
    f.alias = c.name();
    if (f.name.empty() || !names.insert(f.name).second)
      corrupt("FileGDB empty or duplicate field name");
    auto type = c.integer(1);
    if (type > 16)
      unsupported("FileGDB unknown field descriptor layout");
    f.type = static_cast<FieldType>(type);
    f.width = static_cast<std::uint32_t>(c.integer(type == 4 ? 4 : 1));
    auto flags = c.integer(1);
    if (flags & ~7u)
      unsupported("FileGDB unknown field flags");
    f.nullable = flags & 1;
    f.required = flags & 2;
    f.editable = flags & 4;
    if (f.nullable)
      f.null_bit = s.nullable_fields++;
    constexpr std::array<unsigned, 17> widths{2, 4, 4, 8, 0, 8, 4, 0, 0, 0, 38, 38, 0, 8, 8, 8, 10};
    if ((type != 4 && f.width != widths[type]) ||
        (type == 4 && f.width > std::numeric_limits<std::int32_t>::max()))
      corrupt("FileGDB invalid field width");
    if (type == 6) {
      if (objectid || flags != 2)
        corrupt("FileGDB invalid ObjectID descriptor");
      objectid = true;
    } else if (type == 7 || type == 9) {
      if (type == 7 && (geom || s.geometry_type() == 0))
        corrupt("FileGDB inconsistent geometry descriptor");
      if (type == 7)
        geom = true;
      if (type == 9)
        f.raster_column = c.name();
      f.geometry = geometry(c, s, type == 9);
      if (type == 9) {
        f.raster_storage = static_cast<std::uint8_t>(c.integer(1));
        if (f.raster_storage > 2)
          unsupported("FileGDB unknown raster storage");
      }
    } else if (type == 4 || type == 0 || type == 1 || type == 2 || type == 3 || type == 5 ||
               type >= 13) {
      auto n = type == 4 ? c.varuint() : c.integer(1);
      if (n && type != 4 && n != widths[type])
        corrupt("FileGDB invalid default width");
      if (n && !(flags & 4))
        corrupt("FileGDB noneditable field has a default value");
      auto bytes = c.take(n);
      f.default_value.assign(bytes.begin(), bytes.end());
    }
    s.fields.push_back(std::move(f));
  }
  // GDAL WriteFieldDescriptors includes its DEAD BEEF terminator in the
  // declared section length; the format also permits no terminator.
  if (c.remaining() == 4) {
    if (c.integer(4) != 0xefbeadde)
      unsupported("FileGDB unknown descriptor extension");
  } else if (c.remaining()) {
    unsupported("FileGDB unknown descriptor extension");
  }
  if (s.geometry_type() != 0 && !geom)
    corrupt("FileGDB missing geometry descriptor");
  return s;
} catch (HostAllocationFailed const&) {
  throw;
} catch (std::bad_alloc const&) {
  throw HostAllocationFailed("FileGDB schema metadata allocation failed");
}

std::uint32_t family_mask(Schema const& s) noexcept {
  switch (s.geometry_type()) {
  case 1:
    return CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
  case 2:
    return CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT;
  case 3:
    return CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING;
  case 4:
    return CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  default:
    return 0;
  }
}
std::uint32_t axes(Schema const& s) noexcept {
  return s.has_z() ? (s.has_m() ? CUGEO_GEOMETRY_CUDF_AXES_XYZM : CUGEO_GEOMETRY_CUDF_AXES_XYZ)
                   : (s.has_m() ? CUGEO_GEOMETRY_CUDF_AXES_XYM : CUGEO_GEOMETRY_CUDF_AXES_XY);
}

std::vector<RowSpan> parse_index(Schema const& schema, std::span<std::uint8_t const> index,
                                 TableReader const& read) try {
  Cursor c(index);
  auto version = c.integer(4);
  if (version != 3) {
    if (version == 4)
      corrupt("FileGDB table and index versions disagree");
    unsupported("FileGDB unknown index version");
  }
  auto const present = c.integer(4);
  auto const maximum_id = c.integer(4);
  auto const width = c.integer(4);
  if (width < 4 || width > 6)
    unsupported("FileGDB unsupported index offset width");
  auto const logical_blocks = (maximum_id + 1023) / 1024;
  if (maximum_id > std::numeric_limits<std::int32_t>::max())
    corrupt("FileGDB invalid index block or ObjectID count");
  auto const entries = present * 1024;
  auto offsets = c.take(entries * width);
  auto const words = c.integer(4);
  auto const total = c.integer(4);
  auto const repeated_present = c.integer(4);
  c.integer(4);
  if (total < logical_blocks || present > total || repeated_present != present ||
      total > 1u + std::numeric_limits<std::int32_t>::max() / 1024u)
    corrupt("FileGDB inconsistent index trailer counts");
  auto const bitmap = c.take(words * 4);
  if (c.remaining())
    unsupported("FileGDB unknown index trailer extension");
  if (words == 0) {
    if (total != present)
      corrupt("FileGDB invalid dense index trailer");
  } else {
    if (words * 32 < total)
      corrupt("FileGDB invalid sparse index bitmap width");
    std::uint64_t bits{};
    for (std::size_t i = 0; i < bitmap.size(); ++i) {
      auto byte = bitmap[i];
      for (unsigned bit = 0; bit < 8; ++bit) {
        if (!(byte & (1u << bit)))
          continue;
        if (i * 8 + bit >= total)
          corrupt("FileGDB bitmap bit beyond logical blocks");
        ++bits;
      }
    }
    if (bits != present)
      corrupt("FileGDB sparse index rank mismatch");
  }
  if (schema.table.live_rows > entries || schema.table.live_rows > schema.table.file_bytes / 4)
    corrupt("FileGDB live row count exceeds physical storage");
  std::vector<RowSpan> rows;
  std::uint64_t rank{};
  for (std::uint64_t block = 0; block < total; ++block) {
    if (words && !(bitmap[block / 8] & (1u << (block % 8))))
      continue;
    Cursor page(offsets.subspan(static_cast<std::size_t>(rank * 1024 * width),
                                static_cast<std::size_t>(1024 * width)));
    ++rank;
    for (std::uint64_t slot = 0; slot < 1024; ++slot) {
      auto const offset = page.integer(static_cast<unsigned>(width));
      auto const oid = block * 1024 + slot + 1;
      if (oid > maximum_id) {
        if (offset)
          corrupt("FileGDB populated index slot beyond maximum ObjectID");
        continue;
      }
      if (!offset)
        continue;
      if (offset < 40 || offset > schema.table.file_bytes || schema.table.file_bytes - offset < 4 ||
          (offset < schema.descriptor_end && offset + 4 > schema.table.descriptor_offset))
        corrupt("FileGDB record prefix outside table data");
      std::array<std::uint8_t, 4> prefix{};
      read(offset, prefix);
      Cursor length(prefix);
      auto const bytes = length.integer(4);
      if (bytes > std::numeric_limits<std::int32_t>::max() ||
          bytes < (schema.nullable_fields + 7) / 8 ||
          bytes > schema.table.file_bytes - offset - 4 ||
          (offset < schema.descriptor_end && offset + 4 + bytes > schema.table.descriptor_offset))
        corrupt("FileGDB invalid live record length or descriptor overlap");
      if (rows.size() >= schema.table.live_rows)
        corrupt("FileGDB index has more live rows than the table header");
      rows.push_back(
          {static_cast<std::uint32_t>(oid), offset + 4, static_cast<std::uint32_t>(bytes)});
    }
  }
  if (rows.size() != schema.table.live_rows)
    corrupt("FileGDB live row count disagrees with index");
  auto spans = rows;
  std::sort(spans.begin(), spans.end(),
            [](auto const& a, auto const& b) { return a.offset < b.offset; });
  for (std::size_t i = 1; i < spans.size(); ++i)
    if (spans[i].offset < spans[i - 1].offset + spans[i - 1].bytes + 4)
      corrupt("FileGDB live record spans overlap");
  return rows;
} catch (HostAllocationFailed const&) {
  throw;
} catch (std::bad_alloc const&) {
  throw HostAllocationFailed("FileGDB row index allocation failed");
}

}
