// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "osm_pbf_format.hpp"
#include "api_boundary.hpp"
#include <array>
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>
namespace cugeo::geometry::cudf::detail::osm_pbf {
namespace {
[[noreturn]] void malformed() { throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "malformed OSM PBF Blob framing"); }
void read(int fd, u64 at, void* out, u64 n) {
  auto* dest = static_cast<std::uint8_t*>(out);
  while (n) {
    auto got = pread(fd, dest, n, static_cast<off_t>(at));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) malformed();
    at += got; dest += got; n -= got;
  }
}
u64 varint(int fd, u64& at, u64 end) {
  u64 value{};
  for (unsigned shift = 0; shift < 70; shift += 7) {
    if (at == end) malformed();
    std::uint8_t byte; read(fd, at++, &byte, 1);
    if (shift == 63 && byte > 1) malformed();
    value |= u64(byte & 127) << shift;
    if (!(byte & 128)) return value;
  }
  malformed();
}
void skip_group(int fd,u64& at,u64 end,u64 number) {
  std::vector<u64> groups{number};
  while(!groups.empty()) {
    auto key=varint(fd,at,end),field=key>>3,wire=key&7;
    if(!field||field>0x1fffffff)malformed();
    if(wire==3){groups.push_back(field);continue;}
    if(wire==4){if(groups.back()!=field)malformed();groups.pop_back();continue;}
    if(wire==0){varint(fd,at,end);continue;}
    if(wire!=1&&wire!=2&&wire!=5)malformed();
    auto n=wire==2?varint(fd,at,end):wire==1?8:4;
    if(n>end-at)malformed();
    at+=n;
  }
}
}
Catalog catalog(int fd) {
  struct stat st{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0) malformed();
  Catalog result; result.file_bytes = st.st_size;
  u64 at{}; bool have_header{};
  while (at < result.file_bytes) {
    if (result.file_bytes - at < 4) malformed();
    std::array<std::uint8_t, 4> length; read(fd, at, length.data(), 4); at += 4;
    u64 n = (u64(length[0]) << 24) | (u64(length[1]) << 16) | (u64(length[2]) << 8) | length[3];
    // The OSM PBF specification bounds BlobHeader to less than 64 KiB.
    if (!n || n >= 65536 || n > result.file_bytes - at) malformed();
    std::vector<std::uint8_t> bytes(n); read(fd, at, bytes.data(), n); at += n;
    Cursor h{{bytes.data(), n}}; Field f; u64 size{}; bool has_size{}; Span type;
    while (h.next(f)) {
      if (f.number == 1 && f.wire == 2) type = f.bytes;
      if (f.number == 3 && f.wire == 0) { if (f.value > INT32_MAX) malformed(); size = f.value; has_size = true; }
    }
    if (!h.valid || !has_size || !type.size || size > result.file_bytes - at) malformed();
    bool is_header = equal(type, "OSMHeader"), is_data = equal(type, "OSMData");
    auto end = at + size;
    if (!is_header && !is_data) { at = end; continue; }
    if ((!have_header && !is_header) || (have_header && is_header)) malformed();
    if (is_header) have_header = true;
    Blob blob{}; blob.header = is_header;
    bool payload{}, expanded{}; unsigned encodings{};
    while (at < end) {
      auto tag = varint(fd, at, end); auto number = tag >> 3; auto wire = tag & 7;
      if (!number || number > 0x1fffffff) malformed();
      if (wire == 0) {
        auto value = varint(fd, at, end);
        if (number == 2) { if (value > INT32_MAX) malformed(); blob.output_size = value; expanded = true; }
      } else if (wire == 2 || wire == 1 || wire == 5) {
        auto len = wire == 2 ? varint(fd, at, end) : wire == 1 ? 8 : 4;
        if (len > end - at) malformed();
        if (wire == 2 && (number == 1 || (number >= 3 && number <= 7))) {
          ++encodings;
          if (number != 1 && number != 3) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "OSM PBF optional Blob codec");
          blob.input = at; blob.input_size = len; blob.compressed = number == 3; payload = true;
        }
        at += len;
      } else if(wire==3)skip_group(fd,at,end,number);
      else malformed();
    }
    if (!payload || encodings != 1 || (blob.compressed && !expanded)) malformed();
    if (!blob.compressed) blob.output_size = blob.input_size;
    // Blob's uncompressed payload is strictly smaller than 32 MiB by format.
    if (blob.output_size >= (u64{32} << 20)) malformed();
    if (blob.output_size > UINT64_MAX - result.expanded_bytes) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "OSM PBF expanded payload extent");
    blob.output = result.expanded_bytes; result.expanded_bytes += blob.output_size;
    result.blobs.push_back(blob);
  }
  if (!have_header) malformed();
  return result;
}
void header(Span bytes) {
  Cursor cursor{bytes}; Field field; bool schema{};
  while (cursor.next(field)) if (field.number == 4 && field.wire == 2) {
    if (equal(field.bytes, "OsmSchema-V0.6")) schema = true;
    else if (!equal(field.bytes, "DenseNodes")) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "OSM PBF unsupported required feature");
  }
  if (!cursor.valid || !schema) malformed();
}
std::vector<char const*> fields(Layer layer) {
  std::vector<char const*> result;
  for(unsigned i=0;i<field_count(layer);++i)result.push_back(field_name(layer,i));
  return result;
}
}
