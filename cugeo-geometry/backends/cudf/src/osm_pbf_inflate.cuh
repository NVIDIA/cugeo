// SPDX-FileCopyrightText: Copyright (C) 2002-2013 Mark Adler
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND Zlib
// Altered source version of puff.c (zlib 1.3.1 contrib/puff, version 2.3): the
// Huffman construct, decode, fixed and dynamic steps, ported to device code; see
// cugeo-geometry/NOTICE.
#pragma once

#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf::osm_pbf {
enum class InflateStatus : std::uint8_t { success, invalid_data };

namespace inflate_detail {
struct Bits {
  std::uint8_t const* data;
  std::size_t size, pos{};
  unsigned value{}, available{};
  bool valid{true};

  // Callers request at most 16 bits; refill never holds more than 23 bits.
  __device__ unsigned read(unsigned n) {
    while (available < n) {
      if (pos == size) { valid = false; return 0; }
      value |= unsigned(data[pos++]) << available;
      available += 8;
    }
    auto result = value & ((1u << n) - 1);
    value >>= n;
    available -= n;
    return result;
  }
  __device__ void align() { value = 0; available = 0; }
};

struct Huffman {
  std::uint16_t counts[16]{}, symbols[288];

  __device__ bool build(std::uint8_t const* lengths, unsigned n) {
    for (auto& count : counts) count = 0;
    unsigned max = 0;
    for (unsigned i = 0; i < n; ++i) {
      ++counts[lengths[i]];
      if (lengths[i] > max) max = lengths[i];
    }
    int left = 1;
    for (unsigned i = 1; i <= 15; ++i) {
      left = 2 * left - counts[i];
      if (left < 0) return false;
    }
    // Deflate permits an empty distance tree or a single one-bit symbol.
    if (left && max > 1) return false;
    unsigned offsets[16]{};
    for (unsigned i = 1; i < 15; ++i) offsets[i + 1] = offsets[i] + counts[i];
    for (unsigned i = 0; i < n; ++i)
      if (lengths[i]) symbols[offsets[lengths[i]]++] = static_cast<std::uint16_t>(i);
    return true;
  }

  __device__ int decode(Bits& bits) const {
    unsigned code = 0, first = 0, index = 0;
    for (unsigned len = 1; len <= 15; ++len) {
      code = (code << 1) | bits.read(1);
      if (!bits.valid) return -1;
      if (code - first < counts[len]) return symbols[index + code - first];
      index += counts[len];
      first = (first + counts[len]) << 1;
    }
    return -1;
  }
};

__device__ inline bool trees(Bits& bits, unsigned type, Huffman& literals, Huffman& distances) {
  std::uint8_t lengths[320]{};
  if (type == 1) {
    for (unsigned i = 0; i < 288; ++i)
      lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
    for (unsigned i = 288; i < 320; ++i) lengths[i] = 5;
    return literals.build(lengths, 288) && distances.build(lengths + 288, 32);
  }
  auto nl = bits.read(5) + 257;
  auto nd = bits.read(5) + 1;
  auto nc = bits.read(4) + 4;
  if (!bits.valid || nl > 286) return false;
  constexpr unsigned order[]{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
  std::uint8_t code_lengths[19]{};
  for (unsigned i = 0; i < nc; ++i) code_lengths[order[i]] = bits.read(3);
  Huffman codes;
  if (!bits.valid || !codes.build(code_lengths, 19)) return false;
  unsigned used = 0;
  std::uint8_t previous = 0;
  while (used < nl + nd) {
    auto symbol = codes.decode(bits);
    if (symbol < 0) return false;
    if (symbol < 16) { previous = static_cast<std::uint8_t>(symbol); lengths[used++] = previous; continue; }
    if (symbol == 16 && !used) return false;
    auto count = bits.read(symbol == 16 ? 2 : symbol == 17 ? 3 : 7);
    count += symbol == 18 ? 11 : 3;
    if (!bits.valid || count > nl + nd - used) return false;
    if (symbol != 16) previous = 0;
    for (unsigned i = 0; i < count; ++i) lengths[used++] = previous;
  }
  return lengths[256] && literals.build(lengths, nl) && distances.build(lengths + nl, nd);
}

__device__ inline bool compressed(Bits& bits, Huffman const& literals, Huffman const& distances,
                                  std::uint8_t* output, std::size_t size, std::size_t& used) {
  constexpr unsigned length_base[]{3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
                                    31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  constexpr unsigned length_extra[]{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                     2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  constexpr unsigned distance_base[]{1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
                                      193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
                                      4097, 6145, 8193, 12289, 16385, 24577};
  for (;;) {
    auto symbol = literals.decode(bits);
    if (symbol < 0 || symbol > 285) return false;
    if (symbol == 256) return true;
    if (symbol < 256) {
      if (used == size) return false;
      output[used++] = static_cast<std::uint8_t>(symbol);
      continue;
    }
    auto length = length_base[symbol - 257] + bits.read(length_extra[symbol - 257]);
    auto distance_symbol = distances.decode(bits);
    if (!bits.valid || distance_symbol < 0 || distance_symbol > 29) return false;
    auto extra = distance_symbol < 4 ? 0 : (distance_symbol / 2 - 1);
    auto distance = distance_base[distance_symbol] + bits.read(extra);
    if (!bits.valid || distance > used || length > size - used) return false;
    // Forward copying is required when a backreference overlaps its destination.
    for (unsigned i = 0; i < length; ++i) { output[used] = output[used - distance]; ++used; }
  }
}
}

/** Decode the first dictionary-free zlib stream in the calling CUDA lane.
 * Input and output are disjoint device spans, live for the call. Success requires
 * exact output size, complete framing and Adler-32; trailing input is ignored.
 * Invalid data may leave partial output; accesses stay within the spans.
 * Empty output may be null. No allocation
 * or synchronization; work is O(input_size + expected_size), serial within a Blob.
 */
__device__ inline InflateStatus inflate_zlib(std::uint8_t const* input, std::size_t input_size,
                                            std::uint8_t* output, std::size_t expected_size) {
  using namespace inflate_detail;
  constexpr auto invalid = InflateStatus::invalid_data;
  if (!input || input_size < 6 || (!output && expected_size)) return invalid;
  auto cmf = unsigned(input[0]), flg = unsigned(input[1]);
  if ((cmf & 15) != 8 || (cmf >> 4) > 7 || ((cmf << 8) + flg) % 31 || (flg & 32)) return invalid;
  Bits bits{input + 2, input_size - 2};
  std::size_t used = 0;
  unsigned final = 0;
  do {
    final = bits.read(1);
    auto type = bits.read(2);
    if (!bits.valid || type == 3) return invalid;
    if (type == 0) {
      bits.align();
      auto length = bits.read(16);
      auto complement = bits.read(16);
      if (!bits.valid || (length ^ complement) != 65535 || length > expected_size - used ||
          length > bits.size - bits.pos) return invalid;
      for (unsigned i = 0; i < length; ++i) output[used++] = bits.data[bits.pos++];
    } else {
      Huffman literals, distances;
      if (!trees(bits, type, literals, distances) ||
          !compressed(bits, literals, distances, output, expected_size, used))
        return invalid;
    }
  } while (!final);
  if (used != expected_size || bits.size - bits.pos < 4) return invalid;
  unsigned a = 1, b = 0;
  for (std::size_t i = 0; i < used; ++i) {
    a = (a + output[i]) % 65521;
    b = (b + a) % 65521;
  }
  auto tail = bits.data + bits.pos;
  auto checksum = (unsigned(tail[0]) << 24) | (unsigned(tail[1]) << 16) |
                  (unsigned(tail[2]) << 8) | tail[3];
  return ((b << 16) | a) == checksum ? InflateStatus::success : invalid;
}
}
