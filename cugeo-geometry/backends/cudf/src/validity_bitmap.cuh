// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

namespace cugeo::geometry::cudf::detail {

__device__ inline bool bitmap_bit(std::uint8_t const* bits, std::uint64_t bit) {
  return ((bits[bit / 8] >> (bit % 8)) & 1u) != 0;
}

// Repack an LSB0 bitmap slice into zero-offset words. Only bytes intersecting
// the slice are read. Bits beyond the slice, including padded words, are zero.
template <class Word>
struct RepackWord final {
  std::uint8_t const* bits;
  std::uint64_t bit_offset;
  std::int64_t count;
  Word* words;

  __device__ void operator()(std::int64_t word) const {
    static_assert(std::is_unsigned_v<Word> && sizeof(Word) <= sizeof(std::uint32_t));
    constexpr std::int64_t width = sizeof(Word) * 8;
    auto const first = word * width;
    auto const remaining = count - first;
    if (remaining <= 0) {
      words[word] = 0;
      return;
    }
    auto const used = remaining < width ? remaining : width;
    auto const begin = bit_offset + static_cast<std::uint64_t>(first);
    auto const shift = static_cast<std::int64_t>(begin % 8);
    auto const bytes = (shift + used + 7) / 8;
    std::uint64_t window{};
    for (std::int64_t byte = 0; byte < bytes; ++byte) {
      window |= std::uint64_t{bits[begin / 8 + byte]} << (8 * byte);
    }
    words[word] = static_cast<Word>((window >> shift) & ((std::uint64_t{1} << used) - 1));
  }
};

}
