// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Values representable at both numeric tiers must compute identically at either tier.

#include "stage_plan/stage_exact_number.cuh"

namespace cugeo::geometry::cudf::detail::stage::exact {

inline constexpr int kWideLimbs = 8;
inline constexpr int kWideDigits = 154;  // 10^154 < 2^512
inline constexpr u64 kChunk = 10000000000000000000ull;  // 10^19
inline constexpr int kChunkDigits = 19;

// --- unsigned limb arithmetic -----------------------------------------------

template <int N>
struct Limbs final {
  u64 w[N];  // little-endian
};

namespace limbs {

template <int N>
__host__ __device__ inline Limbs<N> of(u128 value) {
  Limbs<N> out{};
  out.w[0] = static_cast<u64>(value);
  if constexpr (N > 1) out.w[1] = static_cast<u64>(value >> 64);
  return out;
}

template <int N>
__host__ __device__ inline bool zero(Limbs<N> const& value) {
  for (int i = 0; i < N; ++i) {
    if (value.w[i] != 0) return false;
  }
  return true;
}

// `value` as M limbs; false when it does not fit.
template <int N, int M>
__host__ __device__ inline bool resize(Limbs<N> const& value, Limbs<M>& out) {
  out = Limbs<M>{};
  for (int i = 0; i < N; ++i) {
    if (i < M) {
      out.w[i] = value.w[i];
    } else if (value.w[i] != 0) {
      return false;
    }
  }
  return true;
}

template <int N>
__host__ __device__ inline bool narrow(Limbs<N> const& value, u128& out) {
  Limbs<2> two{};
  if (!resize(value, two)) return false;
  out = (static_cast<u128>(two.w[1]) << 64) | two.w[0];
  return true;
}

template <int N>
__host__ __device__ inline int compare(Limbs<N> const& a, Limbs<N> const& b) {
  for (int i = N - 1; i >= 0; --i) {
    if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
  }
  return 0;
}

// value *= factor; false when the product leaves N limbs.
template <int N>
__host__ __device__ inline bool multiply(Limbs<N>& value, u64 factor) {
  u128 carry = 0;
  for (auto& limb : value.w) {
    auto const product = static_cast<u128>(limb) * factor + carry;
    limb = static_cast<u64>(product);
    carry = product >> 64;
  }
  return carry == 0;
}

// value += addend; false on a carry out of N limbs.
template <int N>
__host__ __device__ inline bool add(Limbs<N>& value, u64 addend) {
  u128 carry = addend;
  for (auto& limb : value.w) {
    auto const sum = static_cast<u128>(limb) + carry;
    limb = static_cast<u64>(sum);
    carry = sum >> 64;
    if (carry == 0) return true;
  }
  return carry == 0;
}

// value *= 10^count; false when the product leaves N limbs.
template <int N>
__host__ __device__ inline bool scale_up(Limbs<N>& value, int count) {
  if (zero(value)) return true;
  while (count > 0) {
    auto const step = count < kChunkDigits ? count : kChunkDigits;
    if (!multiply(value, static_cast<u64>(pow10(step)))) return false;
    count -= step;
  }
  return true;
}

// a += b; false on a carry out of N limbs.
template <int N>
__host__ __device__ inline bool add(Limbs<N>& a, Limbs<N> const& b) {
  u128 carry = 0;
  for (int i = 0; i < N; ++i) {
    auto const sum = static_cast<u128>(a.w[i]) + b.w[i] + carry;
    a.w[i] = static_cast<u64>(sum);
    carry = sum >> 64;
  }
  return carry == 0;
}

// a -= b for a >= b.
template <int N>
__host__ __device__ inline void subtract(Limbs<N>& a, Limbs<N> const& b) {
  u64 borrow = 0;
  for (int i = 0; i < N; ++i) {
    auto const lhs = a.w[i];
    auto const rhs = b.w[i];
    a.w[i] = lhs - rhs - borrow;
    borrow = (lhs < rhs || (lhs == rhs && borrow != 0)) ? 1 : 0;
  }
}

// a * b; false when the product leaves N limbs.
template <int N>
__host__ __device__ inline bool multiply(Limbs<N> const& a, Limbs<N> const& b, Limbs<N>& out) {
  out = Limbs<N>{};
  for (int i = 0; i < N; ++i) {
    if (a.w[i] == 0) continue;
    u128 carry = 0;
    for (int j = 0; j < N; ++j) {
      if (i + j >= N) {
        if (b.w[j] != 0) return false;
        continue;
      }
      auto const term = static_cast<u128>(a.w[i]) * b.w[j] + out.w[i + j] + carry;
      out.w[i + j] = static_cast<u64>(term);
      carry = term >> 64;
    }
    if (carry != 0) return false;
  }
  return true;
}

// value /= divisor (divisor != 0); returns the remainder.
template <int N>
__host__ __device__ inline u64 divide(Limbs<N>& value, u64 divisor) {
  u128 remainder = 0;
  for (int i = N - 1; i >= 0; --i) {
    auto const current = (remainder << 64) | value.w[i];
    value.w[i] = static_cast<u64>(current / divisor);
    remainder = current % divisor;
  }
  return static_cast<u64>(remainder);
}

template <int N>
__host__ __device__ inline int bit_length(Limbs<N> const& value) {
  for (int i = N - 1; i >= 0; --i) {
    if (value.w[i] != 0) return 64 * i + exact::bit_length(value.w[i]);
  }
  return 0;
}

__host__ __device__ inline int leading_zeros(unsigned value) {
#ifdef __CUDA_ARCH__
  return __clz(static_cast<int>(value));
#else
  return __builtin_clz(value);
#endif
}

// quotient = n / d and remainder = n % d for d != 0 (Knuth, TAOCP 4.3.1
// algorithm D, over 32-bit digits).
template <int M, int N>
__host__ __device__ inline void divide(Limbs<M> const& n, Limbs<N> const& d, Limbs<M>& quotient,
                                       Limbs<N>& remainder) {
  using u32 = unsigned;
  constexpr int kM = 2 * M;
  constexpr int kN = 2 * N;
  u32 u[kM];
  u32 v[kN];
  for (int i = 0; i < M; ++i) {
    u[2 * i] = static_cast<u32>(n.w[i]);
    u[2 * i + 1] = static_cast<u32>(n.w[i] >> 32);
  }
  for (int i = 0; i < N; ++i) {
    v[2 * i] = static_cast<u32>(d.w[i]);
    v[2 * i + 1] = static_cast<u32>(d.w[i] >> 32);
  }
  int m = kM;
  while (m > 0 && u[m - 1] == 0) --m;
  int k = kN;
  while (k > 0 && v[k - 1] == 0) --k;
  u32 q[kM] = {};
  u32 r[kN] = {};
  if (m < k) {
    for (int i = 0; i < m; ++i) r[i] = u[i];
  } else if (k == 1) {
    u64 rest = 0;
    for (int i = m - 1; i >= 0; --i) {
      auto const current = (rest << 32) | u[i];
      q[i] = static_cast<u32>(current / v[0]);
      rest = current % v[0];
    }
    r[0] = static_cast<u32>(rest);
  } else {
    constexpr u64 kBase = u64{1} << 32;
    int const s = leading_zeros(v[k - 1]);
    u32 vn[kN];
    u32 un[kM + 1];
    for (int i = k - 1; i > 0; --i) {
      vn[i] = (v[i] << s) | (s == 0 ? 0u : v[i - 1] >> (32 - s));
    }
    vn[0] = v[0] << s;
    un[m] = s == 0 ? 0u : u[m - 1] >> (32 - s);
    for (int i = m - 1; i > 0; --i) {
      un[i] = (u[i] << s) | (s == 0 ? 0u : u[i - 1] >> (32 - s));
    }
    un[0] = u[0] << s;
    for (int j = m - k; j >= 0; --j) {
      auto const top = (static_cast<u64>(un[j + k]) << 32) | un[j + k - 1];
      u64 qhat = top / vn[k - 1];
      u64 rhat = top - qhat * vn[k - 1];
      while (qhat >= kBase || qhat * vn[k - 2] > ((rhat << 32) | un[j + k - 2])) {
        --qhat;
        rhat += vn[k - 1];
        if (rhat >= kBase) break;
      }
      long long borrow = 0;
      long long t = 0;
      for (int i = 0; i < k; ++i) {
        auto const p = qhat * vn[i];
        t = static_cast<long long>(un[i + j]) - borrow - static_cast<long long>(p & 0xFFFFFFFFull);
        un[i + j] = static_cast<u32>(t);
        borrow = static_cast<long long>(p >> 32) - (t >> 32);
      }
      t = static_cast<long long>(un[j + k]) - borrow;
      un[j + k] = static_cast<u32>(t);
      q[j] = static_cast<u32>(qhat);
      if (t < 0) {
        --q[j];
        long long carry = 0;
        for (int i = 0; i < k; ++i) {
          t = static_cast<long long>(un[i + j]) + vn[i] + carry;
          un[i + j] = static_cast<u32>(t);
          carry = t >> 32;
        }
        un[j + k] = static_cast<u32>(static_cast<long long>(un[j + k]) + carry);
      }
    }
    for (int i = 0; i < k; ++i) {
      r[i] = (un[i] >> s) | (s == 0 ? 0u : static_cast<u32>(static_cast<u64>(un[i + 1]) << (32 - s)));
    }
  }
  for (int i = 0; i < M; ++i) {
    quotient.w[i] = (static_cast<u64>(q[2 * i + 1]) << 32) | q[2 * i];
  }
  for (int i = 0; i < N; ++i) {
    remainder.w[i] = (static_cast<u64>(r[2 * i + 1]) << 32) | r[2 * i];
  }
}

}

using Wide = Limbs<kWideLimbs>;

// 10^154, the first coefficient beyond the wide tier.
__host__ __device__ inline Wide wide_bound() {
  return {{0, 0, 0xaf99d40ae4000000ull, 0x4544b653355155b6ull, 0x27cbd2fe62145f08ull,
           0x5ca47e4f88d45371ull, 0xaafb550ffacfd8faull, 0xbeeefb584aff8603ull}};
}

__host__ __device__ inline bool fits(Wide const& magnitude) {
  return limbs::compare(magnitude, wide_bound()) < 0;
}

// --- values -----------------------------------------------------------------

// A value: (-1)^negative * magnitude * 10^-scale. Zero is never negative.
struct WideNumber final {
  Wide magnitude;
  int scale;
  bool negative;
};

__host__ __device__ inline WideNumber make(Wide const& magnitude, int scale, bool negative) {
  return {magnitude, scale, negative && !limbs::zero(magnitude)};
}

__host__ __device__ inline WideNumber widen(Number const& value) {
  return {limbs::of<kWideLimbs>(value.magnitude), value.scale, value.negative};
}

// The decimal digits of `value`, most significant first, into `out` (at
// least kWideDigits + 1 bytes); returns their count (1 for zero).
__host__ __device__ inline int decimal_digits(Wide value, char* out) {
  u64 chunks[(kWideDigits + kChunkDigits) / kChunkDigits + 1];
  int count = 0;
  do {
    chunks[count++] = limbs::divide(value, kChunk);
  } while (!limbs::zero(value));
  int length = 0;
  for (int c = count - 1; c >= 0; --c) {
    char group[kChunkDigits];
    auto chunk = chunks[c];
    for (int i = kChunkDigits - 1; i >= 0; --i) {
      group[i] = static_cast<char>('0' + chunk % 10);
      chunk /= 10;
    }
    int first = 0;
    if (c == count - 1) {
      while (first < kChunkDigits - 1 && group[first] == '0') ++first;
    }
    for (int i = first; i < kChunkDigits; ++i) out[length++] = group[i];
  }
  return length;
}

// The first `count` (<= 38) of `length` digits, padded with zeros.
__host__ __device__ inline u128 leading(char const* digits, int length, int count) {
  u128 value = 0;
  for (int i = 0; i < count; ++i) {
    value = value * 10 + static_cast<unsigned>(i < length ? digits[i] - '0' : 0);
  }
  return value;
}

// `value`'s magnitude at `scale` (>= value.scale) in N limbs; false beyond.
template <int N>
__host__ __device__ inline bool aligned(WideNumber const& value, int scale, Limbs<N>& out) {
  return limbs::resize(value.magnitude, out) && limbs::scale_up(out, scale - value.scale);
}

__host__ __device__ inline Status finished(Wide const& magnitude, int scale, bool negative,
                                           WideNumber& out) {
  if (!fits(magnitude)) return Status::kOverflow;
  out = make(magnitude, scale, negative);
  return Status::kOk;
}

// numeric_add (numeric_sub with `minus`): the larger scale.
__host__ __device__ inline Status add(WideNumber a, WideNumber b, bool minus, WideNumber& out) {
  if (minus) b.negative = !b.negative && !limbs::zero(b.magnitude);
  auto const scale = a.scale > b.scale ? a.scale : b.scale;
  // One limb above the tier: an operand still beyond 576 bits at the common
  // scale is above 2 * 10^154 while the other keeps its scale (below
  // 10^154), so even their difference exceeds 10^154. Below that, a
  // difference may fit although an operand is past 512 bits.
  Limbs<kWideLimbs + 1> x{};
  Limbs<kWideLimbs + 1> y{};
  if (!aligned(a, scale, x) || !aligned(b, scale, y)) return Status::kOverflow;
  bool negative = a.negative;
  if (a.negative == b.negative) {
    if (!limbs::add(x, y)) return Status::kOverflow;
  } else if (limbs::compare(x, y) >= 0) {
    limbs::subtract(x, y);
  } else {
    limbs::subtract(y, x);
    x = y;
    negative = b.negative;
  }
  Wide magnitude{};
  if (!limbs::resize(x, magnitude)) return Status::kOverflow;
  return finished(magnitude, scale, negative, out);
}

// numeric_mul: exact, the sum of the scales.
__host__ __device__ inline Status multiply(WideNumber const& a, WideNumber const& b,
                                           WideNumber& out) {
  Wide product{};
  if (!limbs::multiply(a.magnitude, b.magnitude, product)) return Status::kOverflow;
  return finished(product, a.scale + b.scale, a.negative != b.negative, out);
}

// numeric_mod: a - trunc(a / b) * b at the larger scale (the dividend's sign).
__host__ __device__ inline Status modulo(WideNumber const& a, WideNumber const& b,
                                         WideNumber& out) {
  if (limbs::zero(b.magnitude)) return Status::kDivisionByZero;
  auto const scale = a.scale > b.scale ? a.scale : b.scale;
  Wide divisor{};
  if (!aligned(b, scale, divisor)) {
    // b was scaled up past 2^512 > |a| at any scale a keeps: a % b = a.
    out = make(a.magnitude, scale, a.negative);
    return Status::kOk;
  }
  // a * 10^k mod b, at once when a * 10^k fits 1024 bits, otherwise as
  // (a mod b) then 19 digits of k at a time (each step below 2^576).
  Limbs<2 * kWideLimbs> x{};
  limbs::resize(a.magnitude, x);
  auto k = scale - a.scale;
  if (auto scaled = x; limbs::scale_up(scaled, k)) {
    x = scaled;
    k = 0;
  }
  Limbs<2 * kWideLimbs> quotient{};
  Wide remainder{};
  limbs::divide(x, divisor, quotient, remainder);
  while (k > 0) {
    auto const step = k < kChunkDigits ? k : kChunkDigits;
    limbs::resize(remainder, x);
    limbs::multiply(x, static_cast<u64>(pow10(step)));
    limbs::divide(x, divisor, quotient, remainder);
    k -= step;
  }
  out = make(remainder, scale, a.negative);
  return Status::kOk;
}

// The decimal weight's parts PostgreSQL's select_div_scale reads: the
// normalized base-10000 weight and the first base-10000 digit.
__host__ __device__ inline void leading_group(WideNumber const& value, int& weight, int& first) {
  weight = 0;
  first = 0;
  if (limbs::zero(value.magnitude)) return;
  char digits[kWideDigits + 1];
  auto const length = decimal_digits(value.magnitude, digits);
  auto const decimal_weight = length - value.scale - 1;
  weight = decimal_weight >= 0 ? decimal_weight / 4 : -((-decimal_weight + 3) / 4);
  // first = floor(magnitude * 10^shift), the leading 4 - (decimal digits
  // the group lacks) digits.
  auto const count = decimal_weight - 4 * weight + 1;
  first = static_cast<int>(leading(digits, length, count));
}

__host__ __device__ inline int division_scale(WideNumber const& a, WideNumber const& b) {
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
__host__ __device__ inline Status divide(WideNumber const& a, WideNumber const& b,
                                         WideNumber& out) {
  if (limbs::zero(b.magnitude)) return Status::kDivisionByZero;
  auto const scale = division_scale(a, b);
  // a / b at `scale` is a * 10^(scale + b.scale - a.scale) / b with
  // scale >= a.scale. A dividend beyond 1024 bits over a divisor below 2^512
  // gives a quotient beyond 2^512.
  Limbs<2 * kWideLimbs> n{};
  if (!limbs::resize(a.magnitude, n) || !limbs::scale_up(n, scale + b.scale - a.scale)) {
    return Status::kOverflow;
  }
  Limbs<2 * kWideLimbs> quotient{};
  Wide remainder{};
  limbs::divide(n, b.magnitude, quotient, remainder);
  // Round half away from zero: remainder >= divisor - remainder.
  Wide rest = b.magnitude;
  limbs::subtract(rest, remainder);
  if (limbs::compare(remainder, rest) >= 0 && !limbs::add(quotient, u64{1})) {
    return Status::kOverflow;
  }
  Wide magnitude{};
  if (!limbs::resize(quotient, magnitude)) return Status::kOverflow;
  return finished(magnitude, scale, a.negative != b.negative, out);
}

// --- conversion to float8 ------------------------------------------------------

// As to_double(Number): false when the scale after dropping trailing zeros
// is above 38.
__host__ __device__ inline bool to_double(WideNumber value, double& out) {
  while (value.scale > kMaxDigits && !limbs::zero(value.magnitude)) {
    auto reduced = value.magnitude;
    if (limbs::divide(reduced, 10) != 0) break;
    value.magnitude = reduced;
    --value.scale;
  }
  if (limbs::zero(value.magnitude)) {
    out = 0.0;
    return true;
  }
  if (value.scale > kMaxDigits) return false;
  auto const divisor = pow10(value.scale);
  Wide quotient{};
  Limbs<2> remainder{};
  limbs::divide(value.magnitude, limbs::of<2>(divisor), quotient, remainder);
  u128 rest = 0;
  limbs::narrow(remainder, rest);
  u128 integer = 0;
  if (limbs::narrow(quotient, integer)) {
    out = rounded_double(integer, rest, divisor, value.negative);
    return true;
  }
  // 54 leading bits of the integer part, the rest sticky.
  auto const drop = limbs::bit_length(quotient) - 54;
  bool sticky = rest != 0;
  u64 top = 0;
  for (int bit = drop + 53; bit >= 0; --bit) {
    auto const set = (quotient.w[bit / 64] >> (bit % 64)) & 1u;
    if (bit >= drop) {
      top = (top << 1) | set;
    } else if (set != 0) {
      sticky = true;
    }
  }
  auto mantissa = top >> 1;
  if ((top & 1u) != 0 && (sticky || (mantissa & 1u) != 0)) ++mantissa;
  auto const magnitude = ::ldexp(static_cast<double>(mantissa), drop + 1);
  out = value.negative ? -magnitude : magnitude;
  return true;
}

// --- order and text -------------------------------------------------------------

__host__ __device__ inline int compare(WideNumber const& a, WideNumber const& b) {
  auto const a_zero = limbs::zero(a.magnitude);
  auto const b_zero = limbs::zero(b.magnitude);
  auto const sign_a = a_zero ? 0 : (a.negative ? -1 : 1);
  auto const sign_b = b_zero ? 0 : (b.negative ? -1 : 1);
  if (sign_a != sign_b) return sign_a < sign_b ? -1 : 1;
  if (sign_a == 0) return 0;
  // Equal signs: the larger common scale holds both magnitudes when their
  // decimal exponents are equal; otherwise the exponent decides.
  char digits[kWideDigits + 1];
  auto const exponent_a = decimal_digits(a.magnitude, digits) - a.scale;
  auto const exponent_b = decimal_digits(b.magnitude, digits) - b.scale;
  int order = 0;
  if (exponent_a != exponent_b) {
    order = exponent_a < exponent_b ? -1 : 1;
  } else {
    auto const scale = a.scale > b.scale ? a.scale : b.scale;
    Wide x{};
    Wide y{};
    aligned(a, scale, x);  // as many digits as the other: fits
    aligned(b, scale, y);
    order = limbs::compare(x, y);
  }
  return sign_a < 0 ? -order : order;
}

// The order key of a wide value: Key's sign and exponent and its leading 38
// digits, then the digits after them (trailing zeros dropped) as text whose
// byte order continues the order: the digits themselves when positive, their
// nines' complement and a closing '~' when negative.
__host__ __device__ inline Key key(WideNumber const& value, char* digits, int& length,
                                   int& tail_start, int& tail_end) {
  length = decimal_digits(value.magnitude, digits);
  tail_start = length < kMaxDigits ? length : kMaxDigits;
  tail_end = length;
  while (tail_end > tail_start && digits[tail_end - 1] == '0') --tail_end;
  if (limbs::zero(value.magnitude)) return {0, 0};
  auto const exponent = length - value.scale;
  auto const mantissa = static_cast<__int128_t>(leading(digits, length, kMaxDigits));
  auto const sign = value.negative ? -1 : 1;
  return {sign * (exponent + (1 << 20)), sign * mantissa};
}

__host__ __device__ inline int tail_size(WideNumber const& value, int tail_start, int tail_end) {
  return tail_end - tail_start + (value.negative ? 1 : 0);
}

__host__ __device__ inline void write_tail(WideNumber const& value, char const* digits,
                                           int tail_start, int tail_end, char* out) {
  for (int i = tail_start; i < tail_end; ++i) {
    *out++ = value.negative ? static_cast<char>('9' - (digits[i] - '0')) : digits[i];
  }
  if (value.negative) *out = '~';
}

__host__ __device__ inline int text_size(WideNumber const& value) {
  char digits[kWideDigits + 1];
  auto const count = decimal_digits(value.magnitude, digits);
  auto const integer = count > value.scale ? count - value.scale : 1;
  return (value.negative ? 1 : 0) + integer + (value.scale > 0 ? 1 + value.scale : 0);
}

__host__ __device__ inline void write_text(WideNumber const& value, char* out) {
  char digits[kWideDigits + 1];
  auto const count = decimal_digits(value.magnitude, digits);
  if (value.negative) *out++ = '-';
  auto const integer = count - value.scale;  // digits before the point
  if (integer <= 0) {
    *out++ = '0';
  } else {
    for (int i = 0; i < integer; ++i) *out++ = digits[i];
  }
  if (value.scale <= 0) return;
  *out++ = '.';
  for (int i = integer; i < 0; ++i) *out++ = '0';
  for (int i = integer > 0 ? integer : 0; i < count; ++i) *out++ = digits[i];
}

// Parses `[-]digits[.digits]` as parse(Number) does, up to 154 digits.
__host__ __device__ inline Status parse(char const* it, char const* end, WideNumber& out) {
  bool const negative = it != end && *it == '-';
  if (negative) ++it;
  Wide magnitude{};
  int scale = 0;
  int integer = 0;
  bool fraction = false;
  for (; it != end; ++it) {
    if (*it == '.' && !fraction && integer > 0) {
      fraction = true;
      continue;
    }
    if (*it < '0' || *it > '9') return Status::kMalformed;
    if (!limbs::multiply(magnitude, 10) ||
        !limbs::add(magnitude, static_cast<u64>(*it - '0')) || !fits(magnitude)) {
      return Status::kOverflow;
    }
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

__device__ inline Status load(Operand const& operand, ::cudf::size_type row, WideNumber& out) {
  auto const i = operand.at(row);
  switch (operand.kind) {
    case Operand::Kind::kText32: {
      auto const* offsets = static_cast<std::int32_t const*>(operand.values);
      return parse(operand.chars + offsets[i], operand.chars + offsets[i + 1], out);
    }
    case Operand::Kind::kText64: {
      auto const* offsets = static_cast<std::int64_t const*>(operand.values);
      return parse(operand.chars + offsets[i], operand.chars + offsets[i + 1], out);
    }
    default: break;
  }
  Number narrow{};
  auto const status = operand.load(row, narrow);
  if (status == Status::kOk) out = widen(narrow);
  return status;
}

}
