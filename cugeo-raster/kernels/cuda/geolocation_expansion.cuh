// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geolocation_numeric.cuh"
#include <initializer_list>

namespace geolocation_inverse {
using namespace geolocation_numeric;

// Each expansion owns a disjoint workspace slot. Terms never occupy the CUDA
// thread stack. Capacity remains the bound of the particular exact expression.
constexpr size_t slot_terms = 5633;
// A conservative liveness sum is 61: two Point objects (30), four retained
// linear rows, six projective locals, four source-form locals, a temporary
// Polynomial (3), at most 12 nested/full-expression temporaries, and two
// exponent-rebased quotient operands. These
// maxima need not coincide. Moves steal slots; all call paths release by RAII.
constexpr size_t slot_count = 64;
constexpr size_t worker_bytes = slot_terms * slot_count * sizeof(double);
struct Arena {
  double *terms;
  unsigned long long occupied = 0;
  unsigned peak = 0;
  uint32_t reason = None;
  uint32_t classification = 4;
  bool exhausted = false;
  bool dyadic = false;
  unsigned *refinement_updates = nullptr;
  __device__ int acquire() {
    if (~occupied == 0ULL) { exhausted = true; return -1; }
    int i = __ffsll(~occupied) - 1;
    occupied |= 1ULL << i;
    peak = max(peak, unsigned(__popcll(occupied)));
    return i;
  }
};
// Arithmetic retries share the work already spent on each isolated branch.
struct RefinementScope {
  Arena &arena;
  unsigned *previous;
  __device__ RefinementScope(Arena &a, unsigned *updates)
      : arena(a), previous(a.refinement_updates) { a.refinement_updates = updates; }
  __device__ ~RefinementScope() { arena.refinement_updates = previous; }
};
template<class Operation>
__device__ auto retry_underflow(Arena &arena, Operation operation) {
  auto result = operation();
  if (arena.reason == Underflow && !arena.exhausted && !arena.dyadic) {
    arena.reason = None;
    arena.dyadic = true;
    result = operation();
    arena.dyadic = false;
  }
  return result;
}
struct Interval { double lo, hi; };
__device__ inline double check(Arena &a, double v) {
  if (a.reason != None || a.exhausted) return v;
  if (a.dyadic) { if (!isfinite(v)) a.reason = Overflow; }
  else checked(v, a.reason);
  return v;
}
__device__ inline Interval interval(Arena &a, double lo, double hi) {
  if (a.reason != None || a.exhausted) return {lo, hi};
  if (!isfinite(lo) || !isfinite(hi)) a.reason = NonFinite;
  check(a, lo); check(a, hi);
  if (lo > hi) a.reason = InvalidPrecondition;
  return {lo, hi};
}
__device__ inline double adjacent(Arena &a, double v, int direction) {
  auto b = static_cast<unsigned long long>(__double_as_longlong(v));
  auto n = v == 0.0 ? (direction < 0 ? (1ULL << 63) | 1 : 1) :
    ((v > 0.0) == (direction > 0) ? b + 1 : b - 1);
  return check(a, __longlong_as_double(n));
}
__device__ inline unsigned long long rank(double v) {
  auto b = static_cast<unsigned long long>(__double_as_longlong(v));
  return b >> 63 ? ~b : b ^ (1ULL << 63);
}
__device__ inline double unrank(unsigned long long b) {
  return __longlong_as_double(b >> 63 ? b ^ (1ULL << 63) : ~b);
}

struct Expansion {
  Arena *arena;
  int slot, len, cap;
  __device__ explicit Expansion(Arena &a, int capacity) : arena(&a), slot(a.acquire()), len(0), cap(capacity) {
    if (a.dyadic) cap = min(int(slot_terms), 3 * capacity);
    if (cap > int(slot_terms)) a.exhausted = true;
  }
  __device__ Expansion(const Expansion &b) : arena(b.arena), slot(b.arena->acquire()), len(b.len), cap(b.cap) {
    if (slot >= 0) for (int i = 0; i < b.len; ++i) data()[i] = b.data()[i];
    len = b.len;
  }
  __device__ Expansion(Expansion &&b) : arena(b.arena), slot(b.slot), len(b.len), cap(b.cap) { b.slot = -1; }
  __device__ ~Expansion() { if (slot >= 0) arena->occupied &= ~(1ULL << slot); }
  __device__ Expansion &operator=(Expansion &&b) {
    if (this != &b) {
      if (slot >= 0) arena->occupied &= ~(1ULL << slot);
      arena = b.arena; slot = b.slot; len = b.len; cap = b.cap; b.slot = -1;
    }
    return *this;
  }
  __device__ double *data() const { return arena->terms + size_t(slot) * slot_terms; }
  // Balanced radix-2^32 digits carry their block exponent in the same word.
  // Sparse exponents preserve exact products below the binary64 exponent range.
  __device__ int digit(int i) const { return int(uint32_t(__double_as_longlong(data()[i]))); }
  __device__ int exponent(int i) const { return int(uint32_t(uint64_t(__double_as_longlong(data()[i])) >> 32)); }
  __device__ static double encoded(int digit, int exponent) {
    return __longlong_as_double(uint64_t(uint32_t(digit)) | (uint64_t(uint32_t(exponent)) << 32));
  }
  __device__ __noinline__ void grow_digit(int64_t value, int power) {
    while (value && good()) {
      int at = 0;
      while (at < len && exponent(at) < power) ++at;
      if (at < len && exponent(at) == power) {
        value += digit(at);
        for (int i = at + 1; i < len; ++i) data()[i-1] = data()[i];
        --len;
      }
      int remainder = int(uint32_t(uint64_t(value)));
      int64_t carry = (value - int64_t(remainder)) / int64_t(0x100000000ULL);
      if (remainder) {
        if (len == cap) { arena->reason = Capacity; return; }
        for (int i = len; i > at; --i) data()[i] = data()[i-1];
        data()[at] = encoded(remainder, power); ++len;
      }
      value = carry; ++power;
    }
  }
  __device__ __noinline__ void scalar_digits(double value) {
    uint64_t raw = uint64_t(__double_as_longlong(value));
    int e = int((raw >> 52) & 2047);
    uint64_t mantissa = (raw & ((1ULL << 52)-1)) | (e ? 1ULL << 52 : 0);
    int power = e ? e - 1023 - 52 : -1074;
    int block = power / 32, shift = power % 32;
    if (shift < 0) { --block; shift += 32; }
    while (mantissa && good()) {
      int width = 32 - shift;
      uint64_t limb = (mantissa & ((1ULL << width)-1)) << shift;
      grow_digit(raw >> 63 ? -int64_t(limb) : int64_t(limb), block++);
      mantissa >>= width; shift = 0;
    }
  }
  __device__ bool good() const { return slot >= 0 && !arena->exhausted && arena->reason == None; }
  __device__ void push(double v) {
    if (!good() || v == 0.0) return;
    if (len == cap) { arena->reason = Capacity; return; }
    data()[len++] = v;
  }
  __device__ static Expansion scalar(Arena &a, double v, int cap = 1) {
    Expansion r(a, cap);
    if (!isfinite(v)) a.reason = NonFinite;
    if (a.dyadic) { if (r.good()) r.scalar_digits(v); return r; }
    r.push(check(a, v));
    return r;
  }
  __device__ int sign() const {
    double v = good() && len ? (arena->dyadic ? double(digit(len-1)) : data()[len - 1]) : 0.0;
    return (v > 0.0) - (v < 0.0);
  }
  // A scaled floating proposal carries no enclosure or sign certificate.
  __device__ double approximate_digits(int block) const {
    double value = 0.0;
    if (good()) for (int i = 0; i < len; ++i)
      value += ldexp(double(digit(i)), 32 * (exponent(i) - block));
    return value;
  }
  __device__ Expansion neg() const {
    Expansion r(*this);
    if (arena->dyadic) {
      r.len = 0;
      if (good()) for (int i = 0; i < len; ++i) r.grow_digit(-int64_t(digit(i)), exponent(i));
      return r;
    }
    if (r.good()) for (int i = 0; i < len; ++i) r.data()[i] = -r.data()[i];
    return r;
  }
  __device__ __noinline__ void grow(double v, Expansion &tmp) {
    if (!good()) return;
    tmp.len = 0;
    for (int i = 0; i < len; ++i) {
      double s, e;
      if (!two_sum(v, data()[i], s, e, arena->reason)) return;
      tmp.push(e); v = s;
    }
    tmp.push(v);
    if (!good()) return;
    len = tmp.len;
    for (int i = 0; i < len; ++i) data()[i] = tmp.data()[i];
  }
  __device__ __noinline__ Expansion add(const Expansion &b, int capacity, bool subtract = false) const {
    Expansion r(*arena, capacity), tmp(*arena, capacity);
    if (arena->dyadic) {
      if (good() && b.good()) {
        for (int i = 0; i < len; ++i) r.grow_digit(digit(i), exponent(i));
        for (int i = 0; i < b.len; ++i)
          r.grow_digit(subtract ? -int64_t(b.digit(i)) : int64_t(b.digit(i)), b.exponent(i));
      }
      return r;
    }
    if (good() && b.good()) {
      for (int i = 0; i < len; ++i) r.grow(data()[i], tmp);
      for (int i = 0; i < b.len; ++i) r.grow(subtract ? -b.data()[i] : b.data()[i], tmp);
    }
    return r;
  }
  __device__ __noinline__ Expansion sub(const Expansion &b, int capacity) const { return add(b, capacity, true); }
  __device__ __noinline__ Expansion mul(const Expansion &b, int capacity) const {
    Expansion r(*arena, capacity), tmp(*arena, capacity);
    if (arena->dyadic) {
      if (good() && b.good()) for (int i = 0; i < len; ++i) for (int j = 0; j < b.len; ++j)
        r.grow_digit(int64_t(digit(i)) * int64_t(b.digit(j)), exponent(i) + b.exponent(j));
      return r;
    }
    if (good() && b.good()) for (int i = 0; i < len; ++i) for (int j = 0; j < b.len; ++j) {
      double p, e;
      if (!two_product(data()[i], b.data()[j], p, e, arena->reason)) return r;
      r.grow(e, tmp); r.grow(p, tmp);
    }
    return r;
  }
  __device__ __noinline__ Expansion times_four() const {
    Expansion r(*this); r.len = 0;
    if (arena->dyadic) {
      if (good()) for (int i = 0; i < len; ++i) r.grow_digit(4 * int64_t(digit(i)), exponent(i));
      return r;
    }
    if (good()) for (int i = 0; i < len; ++i) r.push(check(*arena, data()[i] * 4.0));
    return r;
  }
  __device__ __noinline__ Interval round(int capacity) const {
    double estimate = 0.0;
    if (!good()) return {0.0, 0.0};
    if (arena->dyadic && len) {
      int high = exponent(len-1);
      estimate = check(*arena, ldexp(approximate_digits(high), 32*high));
    } else for (int i = 0; i < len; ++i) estimate = check(*arena, estimate + data()[i]);
    int direction = sub(scalar(*arena, estimate), capacity).sign();
    if (!direction) return {estimate, estimate};
    double neighbor = adjacent(*arena, estimate, direction);
    if (sub(scalar(*arena, neighbor), capacity).sign() == direction) {
      if (!arena->dyadic) arena->reason = Rounding;
      else {
        // Recentring sparse digits can lose low components in the estimate.
        // Exact comparisons, rather than that estimate, establish the bounds.
        double maximum=__longlong_as_double(0x7fefffffffffffffULL);
        Interval bounds=direction>0 ? Interval{neighbor,maximum} : Interval{-maximum,neighbor};
        if (sub(scalar(*arena,bounds.lo),capacity).sign()<0 ||
            sub(scalar(*arena,bounds.hi),capacity).sign()>0) {
          arena->reason=Overflow;return {0,0};
        }
        while (good()) {
          uint64_t lo=rank(bounds.lo),hi=rank(bounds.hi);
          if (hi-lo<=1) return bounds;
          double middle=unrank(lo+(hi-lo)/2);
          int order=sub(scalar(*arena,middle),capacity).sign();
          if (!order) return {middle,middle};
          if (order<0) bounds.hi=middle; else bounds.lo=middle;
        }
        return {0,0};
      }
    }
    return direction < 0 ? Interval{neighbor, estimate} : Interval{estimate, neighbor};
  }
};
__device__ __noinline__ Expansion integer(Arena &a, uint64_t v) {
  return Expansion::scalar(a, double(v >> 32) * 4294967296.0)
    .add(Expansion::scalar(a, double(v & 0xffffffffULL)), 2);
}
__device__ __noinline__ Interval sum(Arena &a, Interval x, Interval y) {
  auto edge = [&](double u, double v) {
    return Expansion::scalar(a, u).add(Expansion::scalar(a, v), 2).round(3);
  };
  return interval(a, edge(x.lo, y.lo).lo, edge(x.hi, y.hi).hi);
}
__device__ __noinline__ Interval product(Arena &a, Interval x, Interval y, bool divide = false) {
  if (a.reason != None || a.exhausted) return {0, 0};
  double lo = INFINITY, hi = -INFINITY;
  if (divide && y.lo <= 0.0 && y.hi >= 0.0) { a.reason = Unsupported; return {0, 0}; }
  for (double u : {x.lo, x.hi}) for (double v : {y.lo, y.hi}) {
    Interval edge;
    if (divide) {
      double q = check(a, u / v);
      if (q == 0.0 && u != 0.0 && !a.dyadic) a.reason = Underflow;
      int sign = Expansion::scalar(a, u)
        .sub(Expansion::scalar(a, q).mul(Expansion::scalar(a, v), 2), 3).sign();
      if (v < 0.0) sign = -sign;
      edge = sign < 0 ? Interval{adjacent(a, q, sign), q} :
        sign > 0 ? Interval{q, adjacent(a, q, sign)} : Interval{q, q};
    } else edge = Expansion::scalar(a, u).mul(Expansion::scalar(a, v), 2).round(3);
    lo = fmin(lo, edge.lo); hi = fmax(hi, edge.hi);
  }
  return interval(a, lo, hi);
}
__device__ __noinline__ Interval quotient_unscaled(const Expansion &n, const Expansion &d, int capacity) {
  Arena &a = *n.arena;
  if (a.reason != None || a.exhausted) return {0, 0};
  int sign = d.sign();
  if (!sign) { a.reason = Unsupported; return {0, 0}; }
  Interval range = product(a, n.round(capacity), d.round(capacity), true);
  auto residual = [&](double v) {
    int r = n.sub(Expansion::scalar(a, v).mul(d, capacity), capacity).sign();
    return sign < 0 ? -r : r;
  };
  while (a.reason == None && !a.exhausted) {
    for (double v : {range.lo, range.hi}) if (!residual(v)) return interval(a, v, v);
    uint64_t lo = rank(range.lo), hi = rank(range.hi);
    if (hi - lo <= 1) return range;
    double middle = unrank(lo + (hi - lo) / 2);
    int r = residual(middle);
    if (!r) return interval(a, middle, middle);
    if (r < 0) range.hi = middle; else range.lo = middle;
  }
  return range;
}
__device__ __noinline__ Interval quotient(const Expansion &n, const Expansion &d, int capacity) {
  if (n.arena->dyadic) {
    Expansion a(n), b(d);
    int block = n.len ? n.exponent(n.len-1) : d.len ? d.exponent(d.len-1) : 0;
    if (d.len) block=max(block,d.exponent(d.len-1));
    for (Expansion *v : {&a,&b}) for (int i=0;i<v->len;++i)
      v->data()[i]=Expansion::encoded(v->digit(i),v->exponent(i)-block);
    return quotient_unscaled(a,b,capacity);
  }
  return quotient_unscaled(n,d,capacity);
}
} // namespace geolocation_inverse
