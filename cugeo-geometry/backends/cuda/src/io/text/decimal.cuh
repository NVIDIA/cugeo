// SPDX-FileCopyrightText: Copyright (c) 2021 The fast_float authors
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The Eisel-Lemire conversion is adapted from fast_float's decimal_to_binary.h;
// see cugeo-geometry/NOTICE.

#pragma once
// Binary64 conversion is round-to-nearest, ties-to-even, identical to strtod.
// Grammar: [+-]? (D+ ('.' D*)? | '.' D+) ([eE] [+-]? D+)?; no special values.
// Exact refinement needs about 1.2 KiB of caller-owned ExactWorkspace;
// kernels place it in shared memory to avoid thread-local stack storage.
#include "pow5_128.cuh"

#include <cmath>
#include <cstdint>

namespace cugeo_geometry_cuda::text {

__host__ __device__ __forceinline__ bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
// Characters that can occur anywhere in a decimal token. A token is the
// maximal run of these characters; the reader decides which delimiter may
// follow it.
__host__ __device__ __forceinline__ bool is_number_char(uint8_t c) {
    return is_digit(c) || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-';
}
// Characters that can begin a decimal token.
__host__ __device__ __forceinline__ bool is_number_start(uint8_t c) {
    return is_digit(c) || c == '.' || c == '+' || c == '-';
}

// Explicit exponents saturate here. The bound exceeds any addressable digit
// count, so a saturated exponent still decides the (infinite or zero) result
// exactly, and every intermediate stays inside int64_t.
inline constexpr int64_t decimal_exponent_clamp = 100000000000000000;  // 1e17

struct DecimalToken {
    uint64_t end;        // one past the maximal number-character run
    int64_t scientific;  // decimal exponent of the leading significant digit
    bool valid;          // the run matches the grammar exactly
    bool zero;           // every mantissa digit is zero
    bool negative;
};

// Boundary detection and grammar validation of the token beginning at begin.
// Also reports the scientific exponent so a caller can decide overflow
// (scientific > 308 is always infinite, scientific < -324 always rounds to
// zero) without converting.
__host__ __device__ inline DecimalToken scan_decimal(const uint8_t* s, uint64_t begin, uint64_t end) {
    DecimalToken t{begin, 0, false, true, false};
    uint64_t run = begin;
    while (run < end && is_number_char(s[run])) ++run;
    t.end = run;
    uint64_t p = begin;
    if (p < run && (s[p] == '+' || s[p] == '-')) { t.negative = s[p] == '-'; ++p; }
    int64_t integer_digits = 0, digits = 0, first_nonzero = -1;
    while (p < run && is_digit(s[p])) {
        if (s[p] != '0' && first_nonzero < 0) first_nonzero = digits;
        ++digits; ++integer_digits; ++p;
    }
    if (p < run && s[p] == '.') {
        ++p;
        while (p < run && is_digit(s[p])) {
            if (s[p] != '0' && first_nonzero < 0) first_nonzero = digits;
            ++digits; ++p;
        }
    }
    if (!digits) return t;
    int64_t exponent = 0;
    if (p < run && (s[p] == 'e' || s[p] == 'E')) {
        ++p;
        bool negative_exponent = false;
        if (p < run && (s[p] == '+' || s[p] == '-')) { negative_exponent = s[p] == '-'; ++p; }
        const uint64_t exponent_begin = p;
        while (p < run && is_digit(s[p])) {
            if (exponent < decimal_exponent_clamp) exponent = exponent * 10 + (s[p] - '0');
            ++p;
        }
        if (p == exponent_begin) return t;
        if (exponent > decimal_exponent_clamp) exponent = decimal_exponent_clamp;
        if (negative_exponent) exponent = -exponent;
    }
    if (p != run) return t;
    t.valid = true;
    t.zero = first_nonzero < 0;
    t.scientific = t.zero ? 0 : integer_digits - 1 - first_nonzero + exponent;
    return t;
}

namespace detail {

// Exact decimal-versus-dyadic comparison. IEEE-754 binary64 rounding needs at
// most 768 significant decimal digits; later digits collapse into a sticky
// bit. Every scaled operand of a finite comparison fits in 96 32-bit limbs.
inline constexpr int big_limbs = 96;
inline constexpr int max_decimal_digits = 768;

struct BigUInt {
    uint32_t limb[big_limbs];
    int size;
};

__device__ __forceinline__ void big_mul_small(BigUInt& v, uint32_t m) {
    uint64_t carry = 0;
#pragma unroll 1
    for (int i = 0; i < v.size; ++i) {
        const uint64_t product = uint64_t(v.limb[i]) * m + carry;
        v.limb[i] = uint32_t(product);
        carry = product >> 32;
    }
    if (carry && v.size < big_limbs) v.limb[v.size++] = uint32_t(carry);
}
__device__ __forceinline__ void big_add_small(BigUInt& v, uint32_t a) {
    uint64_t carry = a;
    for (int i = 0; carry && i < v.size; ++i) {
        const uint64_t sum = uint64_t(v.limb[i]) + carry;
        v.limb[i] = uint32_t(sum);
        carry = sum >> 32;
    }
    if (carry && v.size < big_limbs) v.limb[v.size++] = uint32_t(carry);
}
// Multiplies by 5^power in 5^13 (the largest power of five below 2^32) steps.
__device__ __forceinline__ void big_mul_pow5(BigUInt& v, int power) {
    constexpr uint32_t pow5_13 = 1220703125u;
    while (power >= 13) { big_mul_small(v, pow5_13); power -= 13; }
    uint32_t tail = 1;
    while (power-- > 0) tail *= 5;
    if (tail != 1) big_mul_small(v, tail);
}
__device__ __forceinline__ int big_bit_length(const BigUInt& v) {
    return v.size ? (v.size - 1) * 32 + 32 - __clz(v.limb[v.size - 1]) : 0;
}
__device__ __forceinline__ uint32_t big_shifted_word(const BigUInt& v, int shift, int word) {
    const int word_shift = shift >> 5, bit_shift = shift & 31, source = word - word_shift;
    uint64_t out = 0;
    if (source >= 0 && source < v.size) out = uint64_t(v.limb[source]) << bit_shift;
    if (bit_shift && source > 0 && source - 1 < v.size) out |= uint64_t(v.limb[source - 1]) >> (32 - bit_shift);
    return uint32_t(out);
}
// Compares left * 2^left_shift with right * 2^right_shift.
__device__ __forceinline__ int big_compare_shifted(const BigUInt& left, int left_shift,
                                                   const BigUInt& right, int right_shift) {
    const int common = left_shift < right_shift ? left_shift : right_shift;
    left_shift -= common;
    right_shift -= common;
    const int left_bits = big_bit_length(left) + left_shift;
    const int right_bits = big_bit_length(right) + right_shift;
    if (left_bits != right_bits) return left_bits < right_bits ? -1 : 1;
    for (int i = ((left_bits + 31) >> 5) - 1; i >= 0; --i) {
        const uint32_t a = big_shifted_word(left, left_shift, i), b = big_shifted_word(right, right_shift, i);
        if (a != b) return a < b ? -1 : 1;
    }
    return 0;
}

struct Decimal {
    BigUInt coefficient;
    int exponent10;
    int significant_digits;
    bool sticky;
};

__device__ __forceinline__ void binary64_components(uint64_t bits, uint64_t& significand, int& exponent2) {
    const uint64_t fraction = bits & 0x000fffffffffffffull;
    const int exponent = int((bits >> 52) & 0x7ff);
    if (!exponent) { significand = fraction; exponent2 = -1074; }
    else { significand = (uint64_t(1) << 52) | fraction; exponent2 = exponent - 1075; }
}
// Exact midpoint of two adjacent nonnegative binary64 magnitudes. The
// successor of the largest finite value is 2^1024.
__device__ __forceinline__ void binary64_midpoint(uint64_t lower, uint64_t upper, uint64_t& significand,
                                                  int& exponent2) {
    uint64_t ls, us; int le, ue;
    binary64_components(lower, ls, le);
    if (upper == 0x7ff0000000000000ull) { us = 1; ue = 1024; }
    else binary64_components(upper, us, ue);
    const int common = le < ue ? le : ue;
    significand = (ls << (le - common)) + (us << (ue - common));
    exponent2 = common - 1;
}
// Sign of (decimal - significand * 2^exponent2); left and right are scratch.
__device__ __forceinline__ int compare_decimal_to_dyadic(const Decimal& d, uint64_t significand, int exponent2,
                                                         BigUInt& left, BigUInt& right) {
    left.size = d.coefficient.size;
#pragma unroll 1
    for (int i = 0; i < left.size; ++i) left.limb[i] = d.coefficient.limb[i];
    right.size = 0;
    if (significand) {
        right.limb[0] = uint32_t(significand);
        right.limb[1] = uint32_t(significand >> 32);
        right.size = right.limb[1] ? 2 : 1;
    }
    int left_shift = 0, right_shift = exponent2;
    if (d.exponent10 >= 0) {
        big_mul_pow5(left, d.exponent10);
        left_shift = d.exponent10;
    } else {
        big_mul_pow5(right, -d.exponent10);
        right_shift += -d.exponent10;
    }
    const int comparison = big_compare_shifted(left, left_shift, right, right_shift);
    return comparison == 0 && d.sticky ? 1 : comparison;
}

// The leading significant digits of a grammar-valid token: value = w * 10^q
// exactly unless truncated (a nonzero digit beyond the first 19 significant
// digits was dropped; the value then lies strictly between w * 10^q and
// (w + 1) * 10^q).
struct Significand {
    uint64_t w;
    int64_t q;
    bool truncated, negative;
};
inline constexpr int significand_digits = 19;  // 10^19 < 2^64
__device__ __forceinline__ Significand load_significand(const uint8_t* s, uint64_t begin, uint64_t end) {
    Significand out{0, 0, false, false};
    if (begin < end && (s[begin] == '+' || s[begin] == '-')) { out.negative = s[begin] == '-'; ++begin; }
    int taken = 0;
    int64_t fractional = 0, dropped = 0, explicit_exponent = 0;
    bool fraction = false, negative_exponent = false;
    for (uint64_t p = begin; p < end; ++p) {
        const uint8_t c = s[p];
        if (c == '.') { fraction = true; continue; }
        if (c == 'e' || c == 'E') {
            ++p;
            if (p < end && (s[p] == '+' || s[p] == '-')) { negative_exponent = s[p] == '-'; ++p; }
            for (; p < end; ++p)
                if (explicit_exponent < decimal_exponent_clamp) explicit_exponent = explicit_exponent * 10 + (s[p] - '0');
            break;
        }
        const unsigned digit = c - '0';
        if (fraction) ++fractional;
        if (!out.w && !digit) continue;  // leading zeros
        if (taken < significand_digits) {
            out.w = out.w * 10 + digit;
            ++taken;
        } else {
            ++dropped;
            out.truncated = out.truncated || digit;
        }
    }
    // |explicit| <= 1e17 and the digit counts are addressable, so no overflow.
    out.q = (negative_exponent ? -explicit_exponent : explicit_exponent) - fractional + dropped;
    return out;
}

// Clinger's fast path: a coefficient at most 2^53 and a power of ten at most
// 10^22 are both exact binary64 values, so one IEEE multiply or divide is the
// only rounding.
__device__ __forceinline__ bool parse_clinger(Significand v, double& out) {
    if (v.truncated) return false;
    if (!v.w) { out = v.negative ? -0.0 : 0.0; return true; }
    while (v.w % 10 == 0) { v.w /= 10; ++v.q; }
    constexpr uint64_t exact_integer = uint64_t(1) << 53;
    if (v.w > exact_integer || v.q < -22 || v.q > 22 + 16) return false;
    uint64_t integer = v.w;
    // An integer at most 2^53 times 10^(q-22) is still exact; then one
    // multiply by the exact 10^22 performs the only rounding.
    for (; v.q > 22; --v.q) {
        if (integer > exact_integer / 10) return false;
        integer *= 10;
    }
    double scale = 1.0;
    for (int64_t i = 0; i < (v.q < 0 ? -v.q : v.q); ++i) scale *= 10.0;
    const double magnitude = v.q < 0 ? double(integer) / scale : double(integer) * scale;
    out = v.negative ? -magnitude : magnitude;
    return true;
}

// Eisel-Lemire (fast_float's compute_float for binary64): the correctly
// rounded magnitude bits of w * 10^q for any w < 2^64, from one or two
// 64x64->128 products with the 128-bit power-of-five table. Returns false in
// the one case fast_float's original analysis could not settle cheaply (the
// product's low word saturated outside q in [-27, 55]); callers then use the
// exact path. q outside [-342, 308] saturates to zero or infinity.
__device__ __forceinline__ bool eisel_lemire(uint64_t w, int64_t q, uint64_t& bits) {
    constexpr int mantissa_bits = 52, minimum_exponent = -1023, infinite_power = 0x7ff;
    if (!w || q < pow5_128_smallest) { bits = 0; return true; }
    if (q > pow5_128_largest) { bits = uint64_t(infinite_power) << mantissa_bits; return true; }
    const int lz = __clzll(static_cast<long long>(w));
    w <<= lz;
    const int index = 2 * int(q - pow5_128_smallest);
    const uint64_t first = __ldg(reinterpret_cast<const unsigned long long*>(pow5_128) + index);
    uint64_t high = __umul64hi(w, first), low = w * first;
    constexpr uint64_t precision_mask = UINT64_MAX >> (mantissa_bits + 3);
    if ((high & precision_mask) == precision_mask) {
        const uint64_t second = __ldg(reinterpret_cast<const unsigned long long*>(pow5_128) + index + 1);
        const uint64_t second_high = __umul64hi(w, second);
        low += second_high;
        if (second_high > low) ++high;
    }
    if (low == UINT64_MAX && (q < -27 || q > 55)) return false;
    const int upperbit = int(high >> 63);
    const int shift = upperbit + 64 - mantissa_bits - 3;
    uint64_t mantissa = high >> shift;
    int power2 = int(((152170 + 65536) * int(q)) >> 16) + 63 + upperbit - lz - minimum_exponent;
    if (power2 <= 0) {
        // Subnormal (or zero). Exact ties cannot occur this far below 1.
        if (-power2 + 1 >= 64) { bits = 0; return true; }
        mantissa >>= -power2 + 1;
        mantissa += mantissa & 1;
        mantissa >>= 1;
        power2 = mantissa < (uint64_t(1) << mantissa_bits) ? 0 : 1;
        bits = mantissa | (uint64_t(power2) << mantissa_bits);
        return true;
    }
    // Round half up, except an exact tie (only possible for q in [-4, 23])
    // rounds to even.
    if (low <= 1 && q >= -4 && q <= 23 && (mantissa & 3) == 1 && (mantissa << shift) == high)
        mantissa &= ~uint64_t(1);
    mantissa += mantissa & 1;
    mantissa >>= 1;
    if (mantissa >= (uint64_t(2) << mantissa_bits)) {
        mantissa = uint64_t(1) << mantissa_bits;
        ++power2;
    }
    mantissa &= ~(uint64_t(1) << mantissa_bits);
    if (power2 >= infinite_power) { bits = uint64_t(infinite_power) << mantissa_bits; return true; }
    bits = mantissa | (uint64_t(power2) << mantissa_bits);
    return true;
}
// Eisel-Lemire on a token. A truncated significand is settled only when w
// and w + 1 round to the same value (fast_float's rule); otherwise false.
__device__ __forceinline__ bool parse_eisel_lemire(const Significand& v, double& out) {
    uint64_t bits;
    if (!eisel_lemire(v.w, v.q, bits)) return false;
    if (v.truncated) {
        uint64_t upper;
        if (!eisel_lemire(v.w + 1, v.q, upper) || upper != bits) return false;
    }
    out = __longlong_as_double(static_cast<long long>(bits | (v.negative ? uint64_t(1) << 63 : 0)));
    return true;
}

// A close estimate from the leading 18 significant digits. Its error is a few
// units in the last place, which the midpoint refinement then removes.
__device__ __forceinline__ double close_estimate(const uint8_t* s, uint64_t begin, uint64_t end) {
    if (begin < end && (s[begin] == '+' || s[begin] == '-')) ++begin;
    uint64_t mantissa = 0;
    int stored = 0;
    int64_t significant = 0, fractional = 0, explicit_exponent = 0;
    bool fraction = false, started = false, negative_exponent = false;
    for (uint64_t p = begin; p < end; ++p) {
        const uint8_t c = s[p];
        if (c == '.') { fraction = true; continue; }
        if (c == 'e' || c == 'E') {
            ++p;
            if (p < end && (s[p] == '+' || s[p] == '-')) { negative_exponent = s[p] == '-'; ++p; }
            for (; p < end; ++p)
                if (explicit_exponent < decimal_exponent_clamp) explicit_exponent = explicit_exponent * 10 + (s[p] - '0');
            break;
        }
        const unsigned digit = c - '0';
        if (fraction) ++fractional;
        started = started || digit;
        if (!started) continue;
        ++significant;
        if (stored < 18) { mantissa = mantissa * 10 + digit; ++stored; }
    }
    if (!mantissa) return 0.0;
    const int64_t exponent10 = (negative_exponent ? -explicit_exponent : explicit_exponent) - fractional +
                               (significant > stored ? significant - stored : 0);
    if (exponent10 < -308) {
        const int64_t wanted = -308 - exponent10;
        const int shift = int(wanted < stored - 1 ? wanted : stored - 1);
        double divisor = 1.0;
        for (int i = 0; i < shift; ++i) divisor *= 10.0;
        return (double(mantissa) / divisor) * pow(10.0, double(exponent10 + shift));
    }
    return double(mantissa) * pow(10.0, double(exponent10));
}

__device__ __forceinline__ void load_decimal(const uint8_t* s, uint64_t begin, uint64_t end, Decimal& d) {
    d.coefficient.size = 0;
    d.significant_digits = 0;
    d.sticky = false;
    if (begin < end && (s[begin] == '+' || s[begin] == '-')) ++begin;
    bool fraction = false, significant = false, negative_exponent = false;
    int64_t fractional = 0, discarded = 0, explicit_exponent = 0;
    for (uint64_t p = begin; p < end; ++p) {
        const uint8_t c = s[p];
        if (c == '.') { fraction = true; continue; }
        if (c == 'e' || c == 'E') {
            ++p;
            if (p < end && (s[p] == '+' || s[p] == '-')) { negative_exponent = s[p] == '-'; ++p; }
            for (; p < end; ++p)
                if (explicit_exponent < decimal_exponent_clamp) explicit_exponent = explicit_exponent * 10 + (s[p] - '0');
            break;
        }
        const unsigned digit = c - '0';
        if (fraction) ++fractional;
        significant = significant || digit;
        if (!significant) continue;
        if (d.significant_digits < max_decimal_digits) {
            if (d.coefficient.size) { big_mul_small(d.coefficient, 10); big_add_small(d.coefficient, digit); }
            else if (digit) { d.coefficient.limb[0] = digit; d.coefficient.size = 1; }
            ++d.significant_digits;
        } else {
            ++discarded;
            d.sticky = d.sticky || digit;
        }
    }
    // Callers reach here only for |scientific| <= 324, so this is in range.
    d.exponent10 = int((negative_exponent ? -explicit_exponent : explicit_exponent) - fractional + discarded);
}

}  // namespace detail

// Scratch for one exact conversion. Kernels keep these in shared memory.
struct ExactWorkspace {
    detail::Decimal decimal;
    detail::BigUInt left, right;
};

// Exactly rounded conversion by midpoint refinement.
//
// Error bound relied on: the starting estimate is Eisel-Lemire on the leading
// 19 significant digits when that settles (within one unit in the last place
// of the result: the dropped digits move the value by less than 10^-18
// relative), otherwise double(leading 18 digits) * pow(10, e), within four
// units (truncation below 10^-17 relative, 0.5 ulp for each conversion and
// product, 2 ulp for CUDA's double pow). Each iteration moves one unit, so
// refinement ends within five steps. The 64-step cap is a defect detector:
// reaching it returns false (fail closed) instead of an unproven value.
__device__ __forceinline__ bool parse_exact(const uint8_t* s, uint64_t begin, uint64_t end,
                                            const DecimalToken& token, ExactWorkspace& w, double& out) {
    using namespace detail;
    const uint64_t sign = token.negative ? uint64_t(1) << 63 : 0;
    // Outside the boundary decades the result is proven without scaling:
    // below 1e-324 is under half the smallest subnormal, and 1e309 or more is
    // beyond the overflow midpoint. Decades -324 and 308 take the exact path.
    if (token.zero || token.scientific < -324) {
        out = __longlong_as_double(static_cast<long long>(sign));
        return true;
    }
    if (token.scientific > 308) {
        out = __longlong_as_double(static_cast<long long>(sign | 0x7ff0000000000000ull));
        return true;
    }
    Decimal& d = w.decimal;
    load_decimal(s, begin, end, d);
    uint64_t magnitude;
    const Significand leading = load_significand(s, begin, end);
    if (!eisel_lemire(leading.w, leading.q, magnitude))
        magnitude = static_cast<uint64_t>(__double_as_longlong(close_estimate(s, begin, end))) & 0x7fffffffffffffffull;
    if (magnitude >= 0x7ff0000000000000ull) magnitude = 0x7fefffffffffffffull;
#pragma unroll 1
    for (int iteration = 0; iteration < 64; ++iteration) {
        const bool odd = magnitude & 1;
        uint64_t mid;
        int mid_exp;
        if (magnitude) {
            binary64_midpoint(magnitude - 1, magnitude, mid, mid_exp);
            const int lower = compare_decimal_to_dyadic(d, mid, mid_exp, w.left, w.right);
            if (lower < 0 || (lower == 0 && odd)) { --magnitude; continue; }
        }
        const uint64_t upper = magnitude == 0x7fefffffffffffffull ? 0x7ff0000000000000ull : magnitude + 1;
        binary64_midpoint(magnitude, upper, mid, mid_exp);
        const int higher = compare_decimal_to_dyadic(d, mid, mid_exp, w.left, w.right);
        if (higher > 0 || (higher == 0 && odd)) {
            magnitude = upper;
            if (magnitude != 0x7ff0000000000000ull) continue;
        }
        out = __longlong_as_double(static_cast<long long>(sign | magnitude));
        return true;
    }
    return false;
}

// The workspace-free paths, in order: Clinger (one exact IEEE operation),
// then Eisel-Lemire (one or two 128-bit products). Returns false (leaving out
// untouched) when only the exact path can settle the token.
__device__ __forceinline__ bool parse_fast(const uint8_t* s, uint64_t begin, uint64_t end, double& out) {
    const detail::Significand v = detail::load_significand(s, begin, end);
    return detail::parse_clinger(v, out) || detail::parse_eisel_lemire(v, out);
}

// Exactly rounded binary64 value of a grammar-valid token [begin, token.end)
// as reported by scan_decimal. Overflow yields a signed infinity and underflow
// a signed zero, exactly as strtod. False only if the exact refinement failed
// to converge (see parse_exact); callers must treat that as an invalid number.
__device__ __forceinline__ bool parse_binary64(const uint8_t* s, uint64_t begin, const DecimalToken& token,
                                               ExactWorkspace& w, double& out) {
    if (parse_fast(s, begin, token.end, out)) return true;
    return parse_exact(s, begin, token.end, token, w, out);
}

// Whether a grammar-valid token rounds to infinity: exactly when its
// magnitude is at least 2^1024 - 2^970, the midpoint above the largest finite
// value (a tie rounds to the even 2^1024). Only the 10^308 decade needs a
// digit comparison against that threshold; no conversion or workspace.
__device__ __forceinline__ bool decimal_overflows(const uint8_t* s, uint64_t begin, const DecimalToken& token) {
    if (token.zero || token.scientific < 308) return false;
    if (token.scientific > 308) return true;
    static const char threshold[] =
        "179769313486231580793728971405303415079934132710037826936173778980444968292764750946649017977587207"
        "096330286416692887910946555547851940402630657488671505820681908902000708383676273854845817711531764"
        "475730270069855571366959622842914819860834936475292719074168444365510704342711559699508093042880177"
        "904174497792";
    constexpr unsigned threshold_digits = sizeof(threshold) - 1;  // 309
    unsigned index = 0;
    bool significant = false;
    for (uint64_t p = begin; p < token.end; ++p) {
        const uint8_t c = s[p];
        if (c == 'e' || c == 'E') break;
        if (!is_digit(c)) continue;
        if (!significant && c == '0') continue;
        significant = true;
        const uint8_t t = index < threshold_digits ? uint8_t(threshold[index]) : uint8_t('0');
        ++index;
        if (c != t) return c > t;
    }
    // Every token digit matched; the value is below the threshold only if
    // the threshold has a later nonzero digit.
    for (; index < threshold_digits; ++index)
        if (threshold[index] != '0') return false;
    return true;
}

}  // namespace cugeo_geometry_cuda::text
