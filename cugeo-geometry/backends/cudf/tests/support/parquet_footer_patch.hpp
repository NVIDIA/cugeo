// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "host_io.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

namespace cugeo::geometry::cudf::test {

// The Thrift compact encoding of the i64 `value`: zigzag, then varint.
inline std::vector<std::uint8_t> zigzag_varint(std::int64_t value) {
  auto bits = (static_cast<std::uint64_t>(value) << 1) ^ static_cast<std::uint64_t>(value >> 63);
  std::vector<std::uint8_t> encoded;
  do {
    auto const low = static_cast<std::uint8_t>(bits & 0x7f);
    bits >>= 7;
    encoded.push_back(bits != 0 ? static_cast<std::uint8_t>(low | 0x80) : low);
  } while (bits != 0);
  return encoded;
}

// Replaces `from`, which must occur exactly once in the footer of the Parquet
// file at `path`, by `to`, and rewrites the footer length. Page offsets in
// the footer point before it and stay valid.
inline void patch_footer(std::filesystem::path const& path, std::vector<std::uint8_t> const& from,
                         std::vector<std::uint8_t> const& to) {
  auto const fail = [&](char const* what) {
    std::fprintf(stderr, "patch footer of %s: %s\n", path.c_str(), what);
    std::abort();
  };
  std::vector<std::uint8_t> file;
  {
    std::ifstream in{path, std::ios::binary};
    file.assign(std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{});
  }
  if (file.size() <= 12) fail("no footer");
  auto const tail = file.size() - 8;
  std::uint32_t length{};
  for (std::size_t i = 0; i < 4; ++i)
    length |= static_cast<std::uint32_t>(file[tail + i]) << (8 * i);
  if (length > tail - 4) fail("footer length exceeds the file");
  auto const begin = file.begin() + static_cast<std::ptrdiff_t>(tail - length);
  auto const end = file.begin() + static_cast<std::ptrdiff_t>(tail);
  auto const found = std::search(begin, end, from.begin(), from.end());
  if (found == end || std::search(found + 1, end, from.begin(), from.end()) != end)
    fail("the patched bytes do not occur exactly once");
  auto const at = found - file.begin();
  file.erase(found, found + static_cast<std::ptrdiff_t>(from.size()));
  file.insert(file.begin() + at, to.begin(), to.end());
  length = static_cast<std::uint32_t>(length + to.size() - from.size());
  auto const new_tail = file.size() - 8;
  for (std::size_t i = 0; i < 4; ++i)
    file[new_tail + i] = static_cast<std::uint8_t>(length >> (8 * i));
  write_file(path, file);
}

}
