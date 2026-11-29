// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstddef>
#include <limits>
#ifdef __CUDACC__
#define OSM_HD __host__ __device__
#else
#define OSM_HD
#endif
namespace cugeo::geometry::cudf::detail::osm_pbf {
using u64 = std::uint64_t;
using i64 = std::int64_t;
struct Span { std::uint8_t const* data{}; u64 size{}; };
OSM_HD inline bool equal(Span s, char const* text) {
  u64 i{}; for (; i < s.size; ++i) if (!text[i] || s.data[i] != static_cast<std::uint8_t>(text[i])) return false;
  return text[i] == 0;
}
OSM_HD inline bool equal(Span a, Span b) {
  if (a.size != b.size) return false;
  for (u64 i = 0; i < a.size; ++i) if (a.data[i] != b.data[i]) return false;
  return true;
}
OSM_HD inline bool starts(Span s, char const* text) {
  for (u64 i = 0; text[i]; ++i) if (i == s.size || s.data[i] != static_cast<std::uint8_t>(text[i])) return false;
  return true;
}
OSM_HD inline i64 zigzag(u64 n) { return static_cast<i64>((n >> 1) ^ (0u - (n & 1))); }
OSM_HD inline bool add_delta(i64& value, i64 delta) {
  value = static_cast<i64>(static_cast<u64>(value) + static_cast<u64>(delta));
  return true;
}
struct Field { unsigned number{}, wire{}; u64 value{}; Span bytes{}; };
struct Cursor {
  Span span; u64 at{}; bool valid{true};
  OSM_HD explicit Cursor(Span s = {}) : span(s) {}
  OSM_HD u64 varint() {
    u64 out{};
    for (unsigned shift = 0; shift < 70; shift += 7) {
      if (at == span.size) { valid = false; return 0; }
      auto c = span.data[at++];
      if (shift == 63 && c > 1) { valid = false; return 0; }
      out |= u64(c & 127) << shift;
      if (!(c & 128)) return out;
    }
    valid = false; return 0;
  }
  OSM_HD Span take(u64 size) {
    if (size > span.size - at) { valid = false; return {}; }
    Span out{span.data + at, size}; at += size; return out;
  }
  OSM_HD bool next(Field& f) {
    if (!valid || at == span.size) return false;
    auto tag = varint(); f = {}; f.number = static_cast<unsigned>(tag >> 3); f.wire = tag & 7;
    if (!valid || !(tag >> 3) || tag >> 3 > 0x1fffffff) { valid = false; return false; }
    switch (f.wire) {
      case 0: f.value = varint(); break;
      case 1: f.bytes = take(8); break;
      case 2: { auto n = varint(); if (valid) f.bytes = take(n); break; }
      case 5: f.bytes = take(4); break;
      case 3: {
        // Unknown protobuf groups are skipped without a recursion stack.
        u64 depth = 1;
        while (valid && depth) {
          if (at == span.size) { valid = false; break; }
          auto nested = varint(); auto wire = nested & 7;
          if (!(nested >> 3) || nested >> 3 > 0x1fffffff) { valid = false; break; }
          if (wire == 3) ++depth;
          else if (wire == 4) { --depth; if (!depth && nested >> 3 != f.number) valid = false; }
          else if (wire == 0) (void)varint();
          else if (wire == 1) (void)take(8);
          else if (wire == 5) (void)take(4);
          else if (wire == 2) { auto n = varint(); if (valid) (void)take(n); }
          else valid = false;
        }
        break;
      }
      default: valid = false;
    }
    return valid;
  }
};
struct Packed {
  Cursor fields, values, nested; unsigned number, wrapper;
  OSM_HD Packed(Span message, unsigned n, unsigned outer = 0)
      : fields(message), number(n), wrapper(outer) {}
  OSM_HD bool next_field(Field& field) {
    if (!wrapper) return fields.next(field);
    for (;;) {
      if (nested.next(field)) return true;
      if (!nested.valid) { fields.valid = false; return false; }
      Field outer;
      bool found = false;
      while (fields.next(outer)) if (outer.number == wrapper && outer.wire == 2) {
        nested = Cursor(outer.bytes); found = true; break;
      }
      if (!found) return false;
    }
  }
  OSM_HD bool next(u64& value) {
    if (!values.valid || !fields.valid) return false;
    if (values.at < values.span.size) { value = values.varint(); return values.valid; }
    Field field;
    while (next_field(field)) {
      if (field.number != number) continue;
      if (field.wire == 0) { value = field.value; return true; }
      if (field.wire != 2) continue;
      values = Cursor(field.bytes);
      if (values.span.size) { value = values.varint(); return values.valid; }
    }
    return false;
  }
  OSM_HD bool valid() const { return fields.valid && values.valid && nested.valid; }
};
}
#undef OSM_HD
