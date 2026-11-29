// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Strict RFC 8259 JSON validation of one complete value (no trailing
// content), for JSON text the backend copies verbatim into output metadata.

#include <cstddef>
#include <string_view>

namespace cugeo::geometry::cudf::detail {
namespace json_validate_detail {

constexpr std::size_t kMaximumDepth = 256;

inline void space(std::string_view text, std::size_t& at) noexcept {
  while (at < text.size() &&
         (text[at] == ' ' || text[at] == '\t' || text[at] == '\n' || text[at] == '\r'))
    ++at;
}

inline bool literal(std::string_view text, std::size_t& at, std::string_view word) noexcept {
  if (text.substr(at, word.size()) != word) return false;
  at += word.size();
  return true;
}

inline bool hex(char c) noexcept {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool string(std::string_view text, std::size_t& at) noexcept {
  if (at >= text.size() || text[at] != '"') return false;
  ++at;
  while (at < text.size()) {
    auto const c = static_cast<unsigned char>(text[at++]);
    if (c == '"') return true;
    if (c < 0x20) return false;
    if (c != '\\') continue;
    if (at >= text.size()) return false;
    auto const escape = text[at++];
    if (escape == 'u') {
      for (int k = 0; k < 4; ++k)
        if (at >= text.size() || !hex(text[at++])) return false;
    } else if (escape != '"' && escape != '\\' && escape != '/' && escape != 'b' &&
               escape != 'f' && escape != 'n' && escape != 'r' && escape != 't') {
      return false;
    }
  }
  return false;
}

inline bool digits(std::string_view text, std::size_t& at) noexcept {
  auto const begin = at;
  while (at < text.size() && text[at] >= '0' && text[at] <= '9') ++at;
  return at != begin;
}

inline bool number(std::string_view text, std::size_t& at) noexcept {
  if (at < text.size() && text[at] == '-') ++at;
  if (at < text.size() && text[at] == '0') ++at;
  else if (!digits(text, at)) return false;
  if (at < text.size() && text[at] == '.') {
    ++at;
    if (!digits(text, at)) return false;
  }
  if (at < text.size() && (text[at] == 'e' || text[at] == 'E')) {
    ++at;
    if (at < text.size() && (text[at] == '+' || text[at] == '-')) ++at;
    if (!digits(text, at)) return false;
  }
  return true;
}

inline bool value(std::string_view text, std::size_t& at, std::size_t depth) noexcept {
  space(text, at);
  if (at >= text.size() || depth > kMaximumDepth) return false;
  auto const c = text[at];
  if (c == '"') return string(text, at);
  if (c == '{' || c == '[') {
    bool const object = c == '{';
    char const close = object ? '}' : ']';
    ++at;
    space(text, at);
    if (at < text.size() && text[at] == close) { ++at; return true; }
    for (;;) {
      if (object) {
        space(text, at);
        if (!string(text, at)) return false;
        space(text, at);
        if (at >= text.size() || text[at++] != ':') return false;
      }
      if (!value(text, at, depth + 1)) return false;
      space(text, at);
      if (at >= text.size()) return false;
      if (text[at] == close) { ++at; return true; }
      if (text[at++] != ',') return false;
    }
  }
  if (c == 't') return literal(text, at, "true");
  if (c == 'f') return literal(text, at, "false");
  if (c == 'n') return literal(text, at, "null");
  return number(text, at);
}

}

// True when text is exactly one JSON value, optionally surrounded by space.
[[nodiscard]] inline bool valid_json(std::string_view text) noexcept {
  std::size_t at{};
  if (!json_validate_detail::value(text, at, 0)) return false;
  json_validate_detail::space(text, at);
  return at == text.size();
}

}
