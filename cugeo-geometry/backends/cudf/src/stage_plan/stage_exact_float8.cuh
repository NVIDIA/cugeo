// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A finite binary64 value decomposes exactly as integer * 2^(32*bin - 1074).

#include <cstdint>
#include <cstring>

namespace cugeo::geometry::cudf::detail::stage {

// Bin width. A double's 53-bit significand shifted by at most 31 bits spans
// 84 bits, so a DECIMAL128 digit sum stays exact for up to 2^(127 - 85) =
// 2^42 values per group (checked at finalization).
constexpr int kExactFloat8BinBits = 32;
constexpr std::int64_t kExactFloat8MaxValues = std::int64_t{1} << 42;
// Bin b weighs 2^(32 b - 1074): bin 0 holds the smallest subnormal. The
// largest finite double sits in bin 2045 / 32 = 63 and spans three 32-bit
// words; a sum of 2^42 values carries two words further.
constexpr int kExactFloat8Words = 72;

// Class codes (the `bin` of a value without finite digits); the digit is 1,
// so a SUM of the digit counts the class.
constexpr std::int32_t kExactFloat8NaN = -1;
constexpr std::int32_t kExactFloat8PositiveInfinity = -2;
constexpr std::int32_t kExactFloat8NegativeInfinity = -3;
constexpr std::int32_t kExactFloat8NegativeZero = -4;

// Sort key of a digit row: the group label above 8 bits of (bin + 8), so a
// group's class codes sort before its bins and its bins ascend.
constexpr int kExactFloat8KeyBinBits = 8;
constexpr std::int32_t kExactFloat8KeyBinBias = 8;

__host__ __device__ inline std::uint64_t exact_float8_key(std::int32_t label, std::int32_t bin) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(label)) << kExactFloat8KeyBinBits) |
         static_cast<std::uint64_t>(bin + kExactFloat8KeyBinBias);
}

struct ExactFloat8Digit final {
  std::int32_t bin{};     // a bin, or a class code
  __int128_t digit{};     // signed; |digit| < 2^84
};

// Returns false for +0, which contributes nothing.
__host__ __device__ inline bool exact_float8_digit(double value, ExactFloat8Digit& out) {
  std::uint64_t bits{};
  std::memcpy(&bits, &value, sizeof(bits));
  auto const negative = (bits >> 63) != 0;
  auto const exponent = static_cast<std::int32_t>((bits >> 52) & 0x7ff);
  auto const fraction = bits & ((std::uint64_t{1} << 52) - 1);
  out.digit = 1;
  if (exponent == 0x7ff) {
    out.bin = fraction != 0 ? kExactFloat8NaN
                            : (negative ? kExactFloat8NegativeInfinity
                                        : kExactFloat8PositiveInfinity);
    return true;
  }
  if (exponent == 0 && fraction == 0) {
    out.bin = kExactFloat8NegativeZero;
    return negative;
  }
  // value = significand * 2^(position - 1074), position >= 0.
  auto const significand = exponent != 0 ? fraction | (std::uint64_t{1} << 52) : fraction;
  auto const position = exponent != 0 ? exponent - 1 : 0;
  out.bin = position / kExactFloat8BinBits;
  auto const magnitude = static_cast<__int128_t>(significand) << (position % kExactFloat8BinBits);
  out.digit = negative ? -magnitude : magnitude;
  return true;
}

}
