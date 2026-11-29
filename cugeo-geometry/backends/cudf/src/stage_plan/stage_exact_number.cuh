// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Division rounds half away from zero at select_div_scale using 256-bit
// intermediates. kOverflow requests a retry at the 154-digit tier.

#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>

#include <cuda/std/cstdint>

#include <cmath>

namespace cugeo::geometry::cudf::detail::stage::exact {

using u64 = unsigned long long;
using u128 = unsigned __int128;

// kOutOfRange: an integer result outside its type (the caller names the type).
enum class Status : unsigned {
  kOk = 0,
  kDivisionByZero = 1,
  kOutOfRange = 2,
  kOverflow = 3,
  kMalformed = 4
};

// 10^n for 0 <= n <= 38.
__host__ __device__ inline u128 pow10(int n) {
  u128 value = 1;
  for (int i = 0; i < n; ++i) value *= 10;
  return value;
}

inline constexpr int kMaxDigits = 38;

// Decimal digits of `value` (1 for zero), at most 39.
__host__ __device__ inline int digits(u128 value) {
  int count = 1;
  u128 bound = 10;
  while (value >= bound) {
    if (++count == 39) break;
    bound *= 10;
  }
  return count;
}

// A value: (-1)^negative * magnitude * 10^-scale. Zero is never negative.
struct Number final {
  u128 magnitude;
  int scale;
  bool negative;
};

__host__ __device__ inline bool fits(u128 magnitude) { return magnitude < pow10(kMaxDigits); }

// --- 256-bit unsigned intermediates -----------------------------------------

struct U256 final {
  u64 w[4];  // little-endian limbs
};

__host__ __device__ inline U256 wide(u128 value) {
  return {{static_cast<u64>(value), static_cast<u64>(value >> 64), 0, 0}};
}

__host__ __device__ inline bool narrow(U256 const& value, u128& out) {
  if (value.w[2] != 0 || value.w[3] != 0) return false;
  out = (static_cast<u128>(value.w[1]) << 64) | value.w[0];
  return true;
}

// value *= factor; false when the product leaves 256 bits.
__host__ __device__ inline bool multiply(U256& value, u64 factor) {
  u128 carry = 0;
  for (auto& limb : value.w) {
    auto const product = static_cast<u128>(limb) * factor + carry;
    limb = static_cast<u64>(product);
    carry = product >> 64;
  }
  return carry == 0;
}

// value *= 10^count; false when the product leaves 256 bits.
__host__ __device__ inline bool scale_up(U256& value, int count) {
  while (count > 0) {
    auto const step = count < 19 ? count : 19;
    if (!multiply(value, static_cast<u64>(pow10(step)))) return false;
    count -= step;
  }
  return true;
}

__host__ __device__ inline U256 product(u128 a, u128 b) {
  U256 result{{0, 0, 0, 0}};
  u64 const x[2] = {static_cast<u64>(a), static_cast<u64>(a >> 64)};
  u64 const y[2] = {static_cast<u64>(b), static_cast<u64>(b >> 64)};
  for (int i = 0; i < 2; ++i) {
    u128 carry = 0;
    for (int j = 0; j < 2; ++j) {
      auto const term = static_cast<u128>(x[i]) * y[j] + result.w[i + j] + carry;
      result.w[i + j] = static_cast<u64>(term);
      carry = term >> 64;
    }
    result.w[i + 2] = static_cast<u64>(carry);
  }
  return result;
}

__host__ __device__ inline int compare(U256 const& a, U256 const& b) {
  for (int i = 3; i >= 0; --i) {
    if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
  }
  return 0;
}

// a + b (both below 2^255, so no carry out).
__host__ __device__ inline U256 add(U256 const& a, U256 const& b) {
  U256 result{};
  u128 carry = 0;
  for (int i = 0; i < 4; ++i) {
    auto const sum = static_cast<u128>(a.w[i]) + b.w[i] + carry;
    result.w[i] = static_cast<u64>(sum);
    carry = sum >> 64;
  }
  return result;
}

// a - b for a >= b.
__host__ __device__ inline U256 subtract(U256 const& a, U256 const& b) {
  U256 result{};
  u64 borrow = 0;
  for (int i = 0; i < 4; ++i) {
    auto const lhs = a.w[i];
    auto const rhs = b.w[i];
    result.w[i] = lhs - rhs - borrow;
    borrow = (lhs < rhs || (lhs == rhs && borrow != 0)) ? 1 : 0;
  }
  return result;
}

// quotient = n / d, returns n % d; d != 0 and d < 2^127.
__host__ __device__ inline u128 divide(U256 const& n, u128 d, U256& quotient) {
  u128 remainder = 0;
  quotient = U256{{0, 0, 0, 0}};
  for (int bit = 255; bit >= 0; --bit) {
    remainder = (remainder << 1) | ((n.w[bit / 64] >> (bit % 64)) & 1u);
    if (remainder >= d) {
      remainder -= d;
      quotient.w[bit / 64] |= u64{1} << (bit % 64);
    }
  }
  return remainder;
}

// --- arithmetic ---------------------------------------------------------------

__host__ __device__ inline Number make(u128 magnitude, int scale, bool negative) {
  return {magnitude, scale, negative && magnitude != 0};
}

// `value`'s magnitude at `scale` (>= value.scale); false beyond 256 bits.
__host__ __device__ inline bool aligned(Number const& value, int scale, U256& out) {
  out = wide(value.magnitude);
  return value.magnitude == 0 || scale_up(out, scale - value.scale);
}

// numeric_add (numeric_sub with `subtract`): the larger scale.
__host__ __device__ inline Status add(Number a, Number b, bool minus, Number& out) {
  if (minus) b.negative = !b.negative && b.magnitude != 0;
  auto const scale = a.scale > b.scale ? a.scale : b.scale;
  U256 x{};
  U256 y{};
  // One operand keeps its scale (below 10^38); the other above 2^256 makes
  // the sum's magnitude exceed 10^38.
  if (!aligned(a, scale, x) || !aligned(b, scale, y)) return Status::kOverflow;
  U256 sum{};
  bool negative = a.negative;
  if (a.negative == b.negative) {
    sum = add(x, y);
  } else if (compare(x, y) >= 0) {
    sum = subtract(x, y);
  } else {
    sum = subtract(y, x);
    negative = b.negative;
  }
  u128 magnitude = 0;
  if (!narrow(sum, magnitude) || !fits(magnitude)) return Status::kOverflow;
  out = make(magnitude, scale, negative);
  return Status::kOk;
}

// numeric_mul: exact, the sum of the scales.
__host__ __device__ inline Status multiply(Number const& a, Number const& b, Number& out) {
  u128 magnitude = 0;
  if (!narrow(product(a.magnitude, b.magnitude), magnitude) || !fits(magnitude)) {
    return Status::kOverflow;
  }
  out = make(magnitude, a.scale + b.scale, a.negative != b.negative);
  return Status::kOk;
}

// numeric_mod: a - trunc(a / b) * b at the larger scale (the dividend's sign).
__host__ __device__ inline Status modulo(Number const& a, Number const& b, Number& out) {
  if (b.magnitude == 0) return Status::kDivisionByZero;
  auto const scale = a.scale > b.scale ? a.scale : b.scale;
  U256 y{};
  u128 divisor = 0;
  if (!aligned(b, scale, y) || !narrow(y, divisor) || divisor >= (u128{1} << 127)) {
    // b was scaled up past 10^38 > |a|, so a kept its scale: a % b = a.
    out = make(a.magnitude, scale, a.negative);
    return Status::kOk;
  }
  U256 x = wide(a.magnitude);
  u128 remainder = 0;
  U256 quotient{};
  if (scale_up(x, scale - a.scale)) {
    remainder = divide(x, divisor, quotient);
  } else {
    // a * 10^k mod b, 19 digits at a time.
    remainder = divide(wide(a.magnitude), divisor, quotient);
    for (int k = scale - a.scale; k > 0;) {
      auto const step = k < 19 ? k : 19;
      remainder = divide(product(remainder, pow10(step)), divisor, quotient);
      k -= step;
    }
  }
  out = make(remainder, scale, a.negative);
  return Status::kOk;
}

// PostgreSQL's normalized NumericVar weight and first base-10000 digit.
__host__ __device__ inline void leading_group(Number const& value, int& weight, int& first) {
  weight = 0;
  first = 0;
  if (value.magnitude == 0) return;
  auto const decimal_weight = digits(value.magnitude) - value.scale - 1;
  weight = decimal_weight >= 0 ? decimal_weight / 4 : -((-decimal_weight + 3) / 4);
  auto const shift = -value.scale - 4 * weight;  // first = floor(magnitude * 10^shift)
  first = static_cast<int>(shift >= 0 ? value.magnitude * pow10(shift)
                                      : value.magnitude / pow10(-shift));
}

// select_div_scale (src/backend/utils/adt/numeric.c).
__host__ __device__ inline int division_scale(Number const& a, Number const& b) {
  int weight1 = 0, first1 = 0, weight2 = 0, first2 = 0;
  leading_group(a, weight1, first1);
  leading_group(b, weight2, first2);
  auto quotient_weight = weight1 - weight2;
  if (first1 <= first2) --quotient_weight;
  auto scale = 16 - quotient_weight * 4;
  if (scale < a.scale) scale = a.scale;
  if (scale < b.scale) scale = b.scale;
  if (scale < 0) scale = 0;
  if (scale > 1000) scale = 1000;
  return scale;
}

// numeric_div: rounded half away from zero at select_div_scale.
__host__ __device__ inline Status divide(Number const& a, Number const& b, Number& out) {
  if (b.magnitude == 0) return Status::kDivisionByZero;
  auto const scale = division_scale(a, b);
  // a / b at `scale` is a * 10^(scale + b.scale - a.scale) / b, and
  // scale >= a.scale. Beyond 256 bits the quotient exceeds 10^38.
  U256 n = wide(a.magnitude);
  if (a.magnitude != 0 && !scale_up(n, scale + b.scale - a.scale)) return Status::kOverflow;
  U256 quotient{};
  auto const remainder = divide(n, b.magnitude, quotient);
  if (remainder >= b.magnitude - remainder) {
    quotient = add(quotient, wide(1));
  }
  u128 magnitude = 0;
  if (!narrow(quotient, magnitude) || !fits(magnitude)) return Status::kOverflow;
  out = make(magnitude, scale, a.negative != b.negative);
  return Status::kOk;
}

// --- conversion to float8 ------------------------------------------------------

__host__ __device__ inline int bit_length(u128 value) {
  int length = 0;
  while (value != 0) {
    ++length;
    value >>= 1;
  }
  return length;
}

// (-1)^negative * (quotient + remainder / divisor) as the nearest binary64,
// ties to even; remainder < divisor <= 10^38.
__host__ __device__ inline double rounded_double(u128 quotient, u128 remainder, u128 divisor,
                                                 bool negative) {
  // Long division producing a 54-bit quotient q (53 mantissa bits and a
  // round bit) with value = q * 2^exponent, plus a sticky bit.
  int exponent = 0;
  bool sticky = false;
  auto const length = bit_length(quotient);
  if (length > 54) {
    auto const drop = length - 54;
    sticky = (quotient & ((u128{1} << drop) - 1)) != 0;
    quotient >>= drop;
    exponent = drop;
  } else {
    // remainder < divisor <= 10^38 < 2^127, so doubling it cannot overflow.
    while (bit_length(quotient) < 54) {
      remainder <<= 1;
      quotient <<= 1;
      if (remainder >= divisor) {
        remainder -= divisor;
        quotient |= 1;
      }
      --exponent;
    }
  }
  sticky = sticky || remainder != 0;
  auto mantissa = static_cast<u64>(quotient >> 1);
  auto const round = (static_cast<u64>(quotient) & 1u) != 0;
  if (round && (sticky || (mantissa & 1u) != 0)) ++mantissa;
  // mantissa <= 2^53 is exact in binary64, and so is the power of two.
  auto const magnitude = ::ldexp(static_cast<double>(mantissa), exponent + 1);
  return negative ? -magnitude : magnitude;
}

// `value` as the nearest binary64, ties to even (numeric_float8), when its
// scale after dropping trailing zeros is at most 38; false otherwise.
__host__ __device__ inline bool to_double(Number value, double& out) {
  while (value.scale > kMaxDigits && value.magnitude % 10 == 0 && value.magnitude != 0) {
    value.magnitude /= 10;
    --value.scale;
  }
  if (value.magnitude == 0) {
    out = 0.0;
    return true;
  }
  if (value.scale > kMaxDigits) return false;
  auto const divisor = pow10(value.scale);
  out = rounded_double(value.magnitude / divisor, value.magnitude % divisor, divisor,
                       value.negative);
  return true;
}

// --- order and text -------------------------------------------------------------

// A total-order key of the value (equal values, at any scales, have equal
// keys): sign, decimal exponent and the coefficient left-aligned to 38 digits.
struct Key final {
  std::int32_t high;
  __int128_t low;
};

__host__ __device__ inline Key key(Number const& value) {
  if (value.magnitude == 0) return {0, 0};
  auto const count = digits(value.magnitude);
  auto const exponent = count - value.scale;  // above -2^20 for any display scale
  auto const mantissa = static_cast<__int128_t>(value.magnitude * pow10(kMaxDigits - count));
  auto const sign = value.negative ? -1 : 1;
  return {sign * (exponent + (1 << 20)), sign * mantissa};
}

__host__ __device__ inline int compare(Number const& a, Number const& b) {
  auto const x = key(a);
  auto const y = key(b);
  if (x.high != y.high) return x.high < y.high ? -1 : 1;
  if (x.low != y.low) return x.low < y.low ? -1 : 1;
  return 0;
}

// Bytes of the PostgreSQL text form: [-]digits[.scale digits].
__host__ __device__ inline int text_size(Number const& value) {
  auto const count = digits(value.magnitude);
  auto const integer = count > value.scale ? count - value.scale : 1;
  return (value.negative ? 1 : 0) + integer + (value.scale > 0 ? 1 + value.scale : 0);
}

__host__ __device__ inline void write_text(Number const& value, char* out) {
  auto const size = text_size(value);
  auto magnitude = value.magnitude;
  auto* cursor = out + size;
  for (int i = 0; i < value.scale; ++i) {
    *--cursor = static_cast<char>('0' + static_cast<int>(magnitude % 10));
    magnitude /= 10;
  }
  if (value.scale > 0) *--cursor = '.';
  do {
    *--cursor = static_cast<char>('0' + static_cast<int>(magnitude % 10));
    magnitude /= 10;
  } while (magnitude != 0);
  if (value.negative) *--cursor = '-';
}

// Parses `[-]digits[.digits]` (the text a stage NUMERIC prints).
__host__ __device__ inline Status parse(char const* it, char const* end, Number& out) {
  bool const negative = it != end && *it == '-';
  if (negative) ++it;
  u128 magnitude = 0;
  int scale = 0;
  int integer = 0;
  bool fraction = false;
  auto const limit = pow10(kMaxDigits);
  for (; it != end; ++it) {
    if (*it == '.' && !fraction && integer > 0) {
      fraction = true;
      continue;
    }
    if (*it < '0' || *it > '9') return Status::kMalformed;
    // A 38-digit magnitude times 10 would wrap u128 (10^39 > 2^128).
    if (magnitude >= limit / 10) return Status::kOverflow;
    magnitude = magnitude * 10 + static_cast<unsigned>(*it - '0');
    if (magnitude >= limit) return Status::kOverflow;
    if (fraction) {
      ++scale;
    } else {
      ++integer;
    }
  }
  if (integer == 0 || (fraction && scale == 0)) return Status::kMalformed;
  out = make(magnitude, scale, negative);
  return Status::kOk;
}

// --- operands -------------------------------------------------------------------

// One operand column on the device: a fixed-point column of a static scale,
// or NUMERIC text.
struct Operand final {
  enum class Kind : std::uint8_t { kDecimal32, kDecimal64, kDecimal128, kText32, kText64 };
  Kind kind;
  int scale;                         // fixed point: the value's scale
  void const* values;                // fixed point: unsliced values; text: unsliced offsets
  char const* chars;                 // text
  ::cudf::bitmask_type const* mask;    // may be null
  ::cudf::size_type first;             // the view's offset

  __device__ ::cudf::size_type at(::cudf::size_type row) const { return first + row; }
  __device__ bool valid(::cudf::size_type row) const {
    return mask == nullptr || ::cudf::bit_is_set(mask, at(row));
  }
  // The value of a valid row.
  __device__ Status load(::cudf::size_type row, Number& out) const {
    auto const i = at(row);
    __int128_t coefficient = 0;
    switch (kind) {
      case Kind::kDecimal32: coefficient = static_cast<std::int32_t const*>(values)[i]; break;
      case Kind::kDecimal64: coefficient = static_cast<std::int64_t const*>(values)[i]; break;
      case Kind::kDecimal128: coefficient = static_cast<__int128_t const*>(values)[i]; break;
      case Kind::kText32: {
        auto const* offsets = static_cast<std::int32_t const*>(values);
        return parse(chars + offsets[i], chars + offsets[i + 1], out);
      }
      case Kind::kText64: {
        auto const* offsets = static_cast<std::int64_t const*>(values);
        return parse(chars + offsets[i], chars + offsets[i + 1], out);
      }
    }
    auto const negative = coefficient < 0;
    auto const magnitude = negative ? static_cast<u128>(-(coefficient + 1)) + 1
                                    : static_cast<u128>(coefficient);
    if (!fits(magnitude)) return Status::kOverflow;
    out = make(magnitude, scale, negative);
    return Status::kOk;
  }
};

// The value of a valid row (the generic kernels' spelling of Operand::load).
__device__ inline Status load(Operand const& operand, ::cudf::size_type row, Number& out) {
  return operand.load(row, out);
}

}
