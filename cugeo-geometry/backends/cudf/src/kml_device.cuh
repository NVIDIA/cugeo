// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kml_format.hpp"
#include <cuda/std/cmath>
#include <cuda/std/limits>

namespace cugeo::geometry::cudf::detail::kml {
struct Work {
  unsigned long long* total{};
  __device__ void add(std::uint64_t steps) const { if (total) atomicAdd(total, static_cast<unsigned long long>(steps)); }
};
struct TextReader {
  std::uint8_t const* data;
  std::uint64_t at, end;
  unsigned pending{}, remaining{};
  bool cdata{}, error{}, attribute{}, markup{}, markup_start{};
  __device__ bool is(char const* s) const {
    auto i = at;
    for (; *s; ++s, ++i) if (i == end || data[i] != *s) return false;
    return true;
  }
  __device__ int get() {
    markup_start = false;
    if (remaining) { auto c = pending & 255; pending >>= 8; --remaining; return c; }
    while (at < end) {
      if (cdata) {
        if (is("]]>")) { at += 3; cdata = false; continue; }
      } else {
        if (is("<![CDATA[")) { at += 9; cdata = true; continue; }
        if (is("<!--")) {
          at += 4; while (at < end && !is("-->")) ++at;
          if (at == end) { error = true; return -1; } at += 3; continue;
        }
        if (data[at] == '<') {
          if (markup) { ++at; markup_start = true; return '<'; }
          error = true; return -1;
        }
        if (data[at] == '&') {
          ++at; auto begin = at;
          while (at < end && data[at] != ';') ++at;
          if (at == end) { error = true; return -1; }
          auto stop = at++; std::uint32_t cp{};
          auto equals = [&](char const* s) {
            auto j = begin; for (; *s; ++s, ++j) if (j == stop || data[j] != *s) return false;
            return j == stop;
          };
          if (equals("amp")) cp = '&'; else if (equals("lt")) cp = '<';
          else if (equals("gt")) cp = '>'; else if (equals("quot")) cp = '"';
          else if (equals("apos")) cp = '\'';
          else if (begin < stop && data[begin] == '#') {
            auto i = begin + 1; unsigned base = 10;
            if (i < stop && data[i] == 'x') { ++i; base = 16; }
            if (i == stop) { error = true; return -1; }
            for (; i < stop; ++i) {
              unsigned c = data[i]; unsigned d = c >= '0' && c <= '9' ? c - '0' :
                  c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : 16;
              if (d >= base || cp > (0x10ffff - d) / base) { error = true; return -1; }
              cp = cp * base + d;
            }
          } else { error = true; return -1; }
          if (!(cp == 9 || cp == 10 || cp == 13 || (cp >= 32 && cp <= 0xd7ff) ||
                (cp >= 0xe000 && cp <= 0xfffd) || (cp >= 0x10000 && cp <= 0x10ffff))) {
            error = true; return -1;
          }
          if (cp < 128) return static_cast<int>(cp);
          if (cp < 0x800) { pending = 0x80 | (cp & 63); remaining = 1; return 0xc0 | (cp >> 6); }
          if (cp < 0x10000) {
            pending = (0x80 | ((cp >> 6) & 63)) | ((0x80 | (cp & 63)) << 8);
            remaining = 2; return 0xe0 | (cp >> 12);
          }
          pending = (0x80 | ((cp >> 12) & 63)) | ((0x80 | ((cp >> 6) & 63)) << 8) |
                    ((0x80 | (cp & 63)) << 16);
          remaining = 3; return 0xf0 | (cp >> 18);
        }
      }
      auto c = data[at++];
      if (c == '\r') { if (at < end && data[at] == '\n') ++at; return attribute ? ' ' : '\n'; }
      if (c < 32 && c != 9 && c != 10) { error = true; return -1; }
      if (attribute && (c == 9 || c == 10)) return ' ';
      return c;
    }
    if (cdata) error = true;
    return -1;
  }
};
__device__ inline bool whitespace(int c) { return c == 32 || c == 9 || c == 10 || c == 13; }
struct Coordinates {
  TextReader text;
  int current;
  __device__ Coordinates(std::uint8_t const* data, Span span) : text{data, span.begin, span.end}, current(text.get()) {}
  __device__ void skip() { while (whitespace(current)) current = text.get(); }
  __device__ bool number(double& value) {
    bool negative = current == '-';
    if (current == '-' || current == '+') current = text.get();
    std::uint64_t mantissa{}; std::int64_t exponent{}; unsigned significant{}; bool digit{}, dot{};
    while ((current >= '0' && current <= '9') || (current == '.' && !dot)) {
      if (current == '.') dot = true;
      else {
        digit = true;
        if (significant < 19) {
          mantissa = mantissa * 10 + unsigned(current - '0');
          if (mantissa) ++significant;
          if (dot) --exponent;
        } else if (!dot) ++exponent;
      }
      current = text.get();
    }
    if (!digit) return false;
    if (current == 'e' || current == 'E') {
      current = text.get(); bool minus = current == '-';
      if (current == '-' || current == '+') current = text.get();
      if (current < '0' || current > '9') return false;
      int explicit_exp{};
      do { if (explicit_exp < 10000) explicit_exp = explicit_exp * 10 + current - '0'; current = text.get(); }
      while (current >= '0' && current <= '9');
      exponent += minus ? -explicit_exp : explicit_exp;
    }
    value = static_cast<double>(mantissa);
    if (!mantissa || exponent < -400) { value = negative ? -0.0 : 0.0; return !text.error; }
    if (exponent > 400) return false;
    if (exponent < -308) { value *= pow(10.0, double(exponent + 308)); exponent = -308; }
    value = exponent < 0 ? value / pow(10.0, double(-exponent)) : value * pow(10.0, double(exponent));
    if (negative) value = -value;
    return ::cuda::std::isfinite(value) && !text.error;
  }
  __device__ bool tuple(double (&value)[3], bool& z) {
    skip(); if (!number(value[0])) return false;
    while (current != -1 && current != ',' && !whitespace(current)) current = text.get();
    skip(); if (current != ',') return false; current = text.get(); skip();
    if (!number(value[1])) return false;
    while (current != -1 && current != ',' && !whitespace(current)) current = text.get();
    if (current == ',') { current = text.get(); skip(); z = true; if (!number(value[2])) return false; }
    else { z = false; value[2] = 0; }
    while (current != -1 && !whitespace(current)) current = text.get();
    return !text.error;
  }
};
struct WkbWriter {
  std::uint8_t* output;
  std::uint64_t size{};
  bool error{};
  __device__ void byte(std::uint8_t value) { if (output) output[size] = value; ++size; }
  __device__ void word(std::uint32_t value) { for (unsigned i = 0; i < 4; ++i) byte(value >> (8 * i)); }
  __device__ void real(double value) {
    auto bits = __double_as_longlong(value); for (unsigned i = 0; i < 8; ++i) byte(bits >> (8 * i));
  }
  __device__ void header(unsigned type, bool z) { byte(1); word(type + (z ? 1000 : 0)); }
};
__device__ inline bool geometry(Element e) {
  return e == Element::point || e == Element::line || e == Element::ring || e == Element::polygon || e == Element::multi || e == Element::unsupported;
}
__device__ inline unsigned family(Node const* nodes, std::uint32_t root) {
  switch (nodes[root].element) {
    case Element::point: return 1;
    case Element::line: case Element::ring: return 2;
    case Element::polygon: return 3;
    case Element::multi: {
      unsigned child{};
      for (auto j = root + 1; j < nodes[root].next; ++j) if (nodes[j].parent == root && geometry(nodes[j].element)) {
        auto e = nodes[j].element;
        auto f = e == Element::point ? 1u : e == Element::line || e == Element::ring ? 2u : e == Element::polygon ? 3u : 7u;
        if (child && child != f) return 7; child = f;
      }
      return child && child < 4 ? child + 3 : 7;
    }
    default: return 7;
  }
}
// Visits, in document order, each coordinates node of root's geometry with the element that holds
// it: a Point, LineString or LinearRing reached from root through MultiGeometry elements only, or a
// boundary LinearRing of a Polygon so reached. Stops when visit returns false. Each node of root's
// subtree is stepped over at most once; returns the steps.
template <class Visit>
__device__ std::uint64_t each_coordinate(Node const* nodes, std::uint32_t root, Visit visit) {
  std::uint64_t steps{};
  auto children = [&](std::uint32_t parent, auto&& each) {
    for (auto child = parent + 1; child < nodes[parent].next; child = nodes[child].next) {
      ++steps;
      if (!each(child)) return false;
    }
    return true;
  };
  auto coordinates = [&](std::uint32_t holder) {
    return children(holder, [&](std::uint32_t child) {
      return nodes[child].element != Element::coordinates || visit(child, nodes[holder].element);
    });
  };
  for (auto j = root; j < nodes[root].next;) {
    ++steps;
    auto e = nodes[j].element;
    if (e == Element::multi) { ++j; continue; }
    bool more = true;
    if (e == Element::point || e == Element::line || e == Element::ring) more = coordinates(j);
    else if (e == Element::polygon) more = children(j, [&](std::uint32_t boundary) {
      if (nodes[boundary].element != Element::outer && nodes[boundary].element != Element::inner) return true;
      return children(boundary, [&](std::uint32_t ring) { return nodes[ring].element != Element::ring || coordinates(ring); });
    });
    if (!more) break;
    j = nodes[j].next;
  }
  return steps;
}
__device__ inline Span coordinate_span(Node const* nodes, std::uint32_t root) {
  for (auto j = root + 1; j < nodes[root].next; ++j)
    if (nodes[j].element == Element::coordinates && nodes[j].parent == root) return nodes[j].text;
  return {};
}
__device__ inline std::uint32_t coordinate_count(std::uint8_t const* data, Span span, bool& z, bool& error, bool first_only = false) {
  Coordinates input(data, span); std::uint64_t count{};
  input.skip();
  while (input.current != -1) {
    double point[3]; bool tuple_z{};
    if (!input.tuple(point, tuple_z)) { error = true; return 0; }
    z |= tuple_z; ++count; if (first_only) break; input.skip();
  }
  error |= input.text.error || count > 0xffffffffu;
  return static_cast<std::uint32_t>(count);
}
__device__ inline void write_coordinates(WkbWriter& out, std::uint8_t const* data, Span span, bool z, bool first_only = false) {
  Coordinates input(data, span); input.skip();
  while (input.current != -1) {
    double point[3]; bool tuple_z{};
    if (!input.tuple(point, tuple_z)) { out.error = true; return; }
    out.real(point[0]); out.real(point[1]); if (z) out.real(point[2]); if (first_only) break; input.skip();
  }
  out.error |= input.text.error;
}
__device__ inline void primitive(WkbWriter& out, std::uint8_t const* data, Node const* nodes,
                                  std::uint32_t root, bool z) {
  auto type = family(nodes, root); out.header(type, z);
  if (type <= 2) {
    auto span = coordinate_span(nodes, root); bool ignored{}, error{};
    auto count = coordinate_count(data, span, ignored, error, type == 1); out.error |= error;
    if (type == 1) {
      if (!count) {
        auto empty = ::cuda::std::numeric_limits<double>::quiet_NaN();
        out.real(empty); out.real(empty); if (z) out.real(empty); return;
      }
    } else out.word(count);
    write_coordinates(out, data, span, z, type == 1);
  } else if (type == 3) {
    std::uint32_t rings{};
    for (auto j = root + 1; j < nodes[root].next; ++j)
      if (nodes[j].element == Element::ring && (nodes[nodes[j].parent].element == Element::outer ||
          nodes[nodes[j].parent].element == Element::inner) && nodes[nodes[j].parent].parent == root) ++rings;
    out.word(rings);
    for (unsigned which = 0; which < 2; ++which)
      for (auto j = root + 1; j < nodes[root].next; ++j)
        if (nodes[j].element == Element::ring && nodes[nodes[j].parent].element == (which ? Element::inner : Element::outer) && nodes[nodes[j].parent].parent == root) {
          auto span = coordinate_span(nodes, j); bool ignored{}, error{};
          auto count = coordinate_count(data, span, ignored, error); out.error |= error;
          out.word(count); write_coordinates(out, data, span, z);
        }
  } else out.error = true;
}
}
