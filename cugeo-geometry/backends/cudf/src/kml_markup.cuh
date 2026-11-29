// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kml_device.cuh"
#include <type_traits>

namespace cugeo::geometry::cudf::detail::kml {
struct Tag {
  std::uint64_t begin{}, end{};
  Span name{}, attributes{};
  std::uint32_t kind{}, error{};
};
enum : unsigned { opening, closing, empty_tag, comment, cdata, instruction, declaration };
__device__ inline bool same(std::uint8_t const* bytes, Span a, Span b) {
  if (a.end - a.begin != b.end - b.begin) return false;
  while (a.begin < a.end) if (bytes[a.begin++] != bytes[b.begin++]) return false;
  return true;
}
__device__ inline bool literal(std::uint8_t const* bytes, Span span, char const* value) {
  while (*value && span.begin < span.end && bytes[span.begin] == *value) { ++span.begin; ++value; }
  return !*value && span.begin == span.end;
}
__device__ inline bool starts(std::uint8_t const* bytes, std::uint64_t at, std::uint64_t end, char const* value) {
  while (*value) { if (at == end || bytes[at++] != *value++) return false; }
  return true;
}
__device__ inline bool name_start(unsigned c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c >= 128;
}
__device__ inline bool name_char(unsigned c) {
  return name_start(c) || c == ':' || (c >= '0' && c <= '9') || c == '-' || c == '.';
}
__device__ inline std::uint64_t colon(std::uint8_t const* bytes, Span name) {
  auto found = name.end;
  for (auto at = name.begin; at < name.end; ++at) if (bytes[at] == ':') {
    if (found != name.end) return name.begin;
    found = at;
  }
  return found;
}
__device__ inline bool valid_name(std::uint8_t const* bytes, Span name) {
  if (name.begin == name.end || !name_start(bytes[name.begin])) return false;
  auto separator = colon(bytes, name);
  return separator == name.end || (separator > name.begin && separator + 1 < name.end && name_start(bytes[separator + 1]));
}
struct Attributes {
  std::uint8_t const* bytes;
  Span span;
  Span name{}, value{};
  bool error{};
  __device__ bool next() {
    auto before = span.begin;
    while (span.begin < span.end && whitespace(bytes[span.begin])) ++span.begin;
    if (span.begin == span.end) return false;
    if (span.begin == before) { error = true; return false; }
    name.begin = span.begin;
    while (span.begin < span.end && name_char(bytes[span.begin])) ++span.begin;
    name.end = span.begin;
    if (!valid_name(bytes, name)) { error = true; return false; }
    while (span.begin < span.end && whitespace(bytes[span.begin])) ++span.begin;
    if (span.begin == span.end || bytes[span.begin++] != '=') { error = true; return false; }
    while (span.begin < span.end && whitespace(bytes[span.begin])) ++span.begin;
    if (span.begin == span.end) { error = true; return false; }
    auto quote = bytes[span.begin++];
    if (quote != '\'' && quote != '"') { error = true; return false; }
    value.begin = span.begin;
    while (span.begin < span.end && bytes[span.begin] != quote) {
      if (bytes[span.begin++] == '<') error = true;
    }
    value.end = span.begin;
    if (span.begin == span.end) { error = true; return false; }
    ++span.begin; return true;
  }
};
struct FieldText {
  TextReader text;
  Attributes attributes{};
  TextReader value{};
  Span name{};
  std::uint64_t cursor{};
  unsigned stage{};
  bool close{}, empty{}, error{};
  __device__ int get() {
    while (true) {
      if (stage==1) { stage=2; cursor=name.begin; if (close) return '/'; }
      if (stage==2) { if (cursor<name.end) return text.data[cursor++]; stage=close ? 8 : 3; }
      if (stage==3) {
        if (attributes.next()) { stage=4; cursor=attributes.name.begin; return ' '; }
        stage=empty ? 9 : 0; return '>';
      }
      if (stage==4) { if (cursor<attributes.name.end) return text.data[cursor++]; stage=5; return '='; }
      if (stage==5) { stage=6; value=TextReader{text.data,attributes.value.begin,attributes.value.end}; value.attribute=true; return '"'; }
      if (stage==6) {
        auto c=value.get(); if (c!=-1) return c;
        error|=value.error; stage=3; return '"';
      }
      if (stage==8) { stage=0; return '>'; }
      if (stage==9) { stage=10; return '<'; }
      if (stage==10) { stage=11; cursor=name.begin; return '/'; }
      if (stage==11) { if (cursor<name.end) return text.data[cursor++]; stage=0; return '>'; }
      auto c=text.get(); error|=text.error;
      if (!text.markup_start) return c;
      auto at=text.at; close=at<text.end && text.data[at]=='/';
      if (close) ++at;
      name.begin=at; while (at<text.end && name_char(text.data[at])) ++at; name.end=at;
      auto begin=at; unsigned quote{};
      while (at<text.end) {
        auto byte=text.data[at];
        if (quote) { if (byte==quote) quote=0; }
        else if (byte=='\'' || byte=='"') quote=byte;
        else if (byte=='>') break;
        ++at;
      }
      if (at==text.end || name.begin==name.end) { error=true; return -1; }
      empty=at>begin && text.data[at-1]=='/';
      attributes=Attributes{text.data,{begin,empty ? at-1 : at}};
      text.at=at+1; stage=1; return '<';
    }
  }
};
// steps counts the attribute bytes scanned.
__device__ inline Span attribute(std::uint8_t const* bytes, Tag const& tag, char const* name, std::uint64_t& steps) {
  Attributes attributes{bytes, tag.attributes};
  Span found{};
  while (attributes.next()) if (literal(bytes, attributes.name, name)) { found = attributes.value; break; }
  steps += attributes.span.begin - tag.attributes.begin;
  return found;
}
__device__ inline Span attribute(std::uint8_t const* bytes, Tag const& tag, char const* name) {
  std::uint64_t steps{};
  return attribute(bytes, tag, name, steps);
}
__device__ inline bool text_literal(std::uint8_t const* bytes, Span span, char const* value) {
  TextReader reader{bytes, span.begin, span.end}; reader.attribute = true;
  int c;
  while ((c = reader.get()) != -1) if (!*value || c != *value++) return false;
  return !*value && !reader.error;
}
// steps counts the byte pairs inspected.
__device__ inline int compare(std::uint8_t const* bytes, Span a, Span b, std::uint64_t& steps) {
  for (; a.begin < a.end && b.begin < b.end; ++a.begin, ++b.begin, ++steps)
    if (bytes[a.begin] != bytes[b.begin]) return bytes[a.begin] < bytes[b.begin] ? -1 : 1;
  ++steps;
  return a.begin < a.end ? 1 : b.begin < b.end ? -1 : 0;
}
__device__ inline int compare(std::uint8_t const* bytes, Span a, Span b) {
  std::uint64_t steps{};
  return compare(bytes, a, b, steps);
}
enum class Namespace : unsigned { absent, kml, gx, foreign, unbound, xml };
// space numbers the namespace: 0 for none, 1 for xml, and from 2 one number per distinct kind and
// decoded URI among the declarations.
struct ResolvedNamespace { Namespace kind; std::uint32_t space{}; };
__device__ inline bool binding(std::uint8_t const* bytes, Span name) {
  return literal(bytes, name, "xmlns") || starts(bytes, name.begin, name.end, "xmlns:");
}
// The prefix a binding attribute declares; empty for the default namespace.
__device__ inline Span bound_prefix(Span name) {
  return name.end - name.begin == 5 ? Span{name.end, name.end} : Span{name.begin + 6, name.end};
}
__device__ inline ResolvedNamespace bound(std::uint8_t const* bytes, Span prefix, Span value) {
  if (text_literal(bytes, value, "http://www.opengis.net/kml/2.2") ||
      text_literal(bytes, value, "http://earth.google.com/kml/2.1")) return {Namespace::kml};
  if (text_literal(bytes, value, "http://www.google.com/kml/ext/2.2")) return {Namespace::gx};
  if (value.begin == value.end) return {prefix.begin == prefix.end ? Namespace::absent : Namespace::unbound};
  return {Namespace::foreign};
}
// One namespace declaration. Its scope is the declaring node's subtree, nodes [node, end); text is
// its URI decoded into the declarations' text buffer; space is its ResolvedNamespace::space.
struct Binding {
  Span prefix{}, text{};
  std::uint32_t node{}, end{}, group{}, level{}, space{};
  Namespace kind{};
};
// compute-sanitizer initcheck reports CUB 3.5 merge sort reading the padding of sorted records as
// uninitialized, even from zeroed input; sorted records carry no padding until CUB's merge sort
// reads none.
static_assert(std::has_unique_object_representations_v<Binding>);
// Declarations sorted by (prefix, node), with the scope ends of each prefix group sorted as
// (group << 32 | end) and the declarations re-sorted by (group, level, node). A group is the run of
// one prefix and is named by its first index; a declaration's level counts the declarations of its
// prefix whose scope holds its node, itself included.
struct Bindings {
  std::uint8_t const* bytes;
  Binding const* by_node;
  std::uint64_t const* ends;
  Binding const* by_level;
  std::uint32_t count;
  // The binding of prefix in scope at node: the innermost declaration of the prefix whose scope
  // holds the node, which is the last one at or before the node at the level of the node.
  // O(log count) comparisons; steps counts them.
  __device__ ResolvedNamespace resolve(std::uint32_t node, Span prefix, std::uint64_t& steps) const {
    if (literal(bytes, prefix, "xml")) return {Namespace::xml, 1};
    ResolvedNamespace none{prefix.begin == prefix.end ? Namespace::absent : Namespace::unbound};
    auto search = [&](std::uint32_t first, std::uint32_t last, auto before) {
      while (first < last) { ++steps; auto mid = first + (last - first) / 2; if (before(mid)) first = mid + 1; else last = mid; }
      return first;
    };
    auto group = search(0, count, [&](std::uint32_t i) { return compare(bytes, by_node[i].prefix, prefix) < 0; });
    auto end = search(group, count, [&](std::uint32_t i) { return compare(bytes, by_node[i].prefix, prefix) == 0; });
    auto opened = search(group, end, [&](std::uint32_t i) { return by_node[i].node <= node; }) - group;
    auto key = (std::uint64_t{group} << 32) | node;
    auto closed = search(group, end, [&](std::uint32_t i) { return ends[i] <= key; }) - group;
    if (opened <= closed) return none;
    auto level = opened - closed;
    auto found = search(group, end, [&](std::uint32_t i) {
      return by_level[i].level < level || (by_level[i].level == level && by_level[i].node <= node);
    });
    if (found == group || by_level[found - 1].level != level) return none;
    return {by_level[found - 1].kind, by_level[found - 1].space};
  }
};
// An attribute of an element with several attributes, keyed for duplicate detection: a binding by
// space binding_space and its raw name, any other attribute by its namespace space and raw local
// name.
struct Attribute {
  Span name{};
  std::uint32_t node{}, space{};
};
static_assert(std::has_unique_object_representations_v<Attribute>);
inline constexpr std::uint32_t binding_space = ~std::uint32_t{0};
struct AttributeOrder {
  std::uint8_t const* bytes; Work work;
  __device__ int order(Attribute const& a, Attribute const& b) const {
    if (a.node != b.node) return a.node < b.node ? -1 : 1;
    if (a.space != b.space) return a.space < b.space ? -1 : 1;
    std::uint64_t steps{};
    auto compared = compare(bytes, a.name, b.name, steps);
    work.add(steps);
    return compared;
  }
  __device__ bool operator()(Attribute const& a, Attribute const& b) const { return order(a, b) < 0; }
};
// Whether node is a metadata key, and its key from its own tag. A SimpleData key's schema is its
// SchemaData parent's, which is then also a key; the caller copies it from that key.
__device__ inline bool field_key(std::uint8_t const* bytes, Tag const* tags, Node const* nodes,
                                std::uint32_t node, Key& key) {
  auto element = nodes[node].element;
  if (element != Element::data && element != Element::simple_data && element != Element::schema_data) return false;
  auto extended = nodes[node].parent;
  if (element == Element::simple_data) {
    if (nodes[extended].element != Element::schema_data) return false;
    extended = nodes[extended].parent;
  } else if (element == Element::schema_data) key.schema = attribute(bytes, tags[node], "schemaUrl");
  auto placemark = nodes[extended].parent;
  if (nodes[extended].element != Element::extended_data || nodes[placemark].element != Element::placemark ||
      !nodes[nodes[placemark].parent].container) return false;
  key.element = element; key.node = node; key.container = nodes[placemark].parent;
  key.name = element == Element::schema_data ? Span{} : attribute(bytes, tags[node], "name");
  return element == Element::schema_data || key.name.begin != key.name.end;
}
}
