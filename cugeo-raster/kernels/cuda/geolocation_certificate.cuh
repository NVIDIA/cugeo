// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geolocation_expansion.cuh"
#include <initializer_list>

namespace geolocation_inverse {
struct Boundary { uint64_t integer; bool half = false; };
struct Axis {
  double offset, step;
  uint64_t index, extent;
  bool center;
  bool negative_index = false;
  __device__ __noinline__ Expansion value(Arena &a, double p) const {
    return Expansion::scalar(a, offset).add(Expansion::scalar(a, step).mul(
      (negative_index ? integer(a, index).neg() : integer(a, index))
        .add(Expansion::scalar(a, center ? 0.5 : 0.0), 9)
        .add(Expansion::scalar(a, p), 9), 9), 9);
  }
  __device__ __noinline__ Expansion difference(Arena &a, Boundary b) const {
    return value(a, 0.0).sub(integer(a, b.integer), 10)
      .sub(Expansion::scalar(a, b.half ? 0.5 : 0.0), 10);
  }
  __device__ __noinline__ int compare(Arena &a, double p, Boundary b) const {
    return value(a, p).sub(integer(a, b.integer), 12)
      .sub(Expansion::scalar(a, b.half ? 0.5 : 0.0), 12).sign();
  }
  __device__ __noinline__ Interval bounds(Arena &a, Interval p) const {
    return interval(a, value(a, step > 0.0 ? p.lo : p.hi).round(10).lo,
      value(a, step > 0.0 ? p.hi : p.lo).round(10).hi);
  }
  __device__ __noinline__ Interval preimage(Arena &a, uint64_t b, Interval r) const {
    while (a.reason == None && !a.exhausted) {
      for (double p : {r.lo, r.hi}) if (compare(a, p, {b}) == 0) return interval(a, p, p);
      uint64_t lo = rank(r.lo), hi = rank(r.hi);
      if (hi - lo <= 1) return r;
      double p = r.lo < 0.0 && r.hi > 0.0 ? 0.0 : unrank(lo + (hi - lo) / 2);
      if ((compare(a, p, {b}) < 0) == (step > 0.0)) r.lo = p; else r.hi = p;
    }
    return r;
  }
  __device__ __noinline__ bool clip(Arena &a, Interval band, Interval &out) const {
    uint64_t lower = step > 0.0 ? 0 : extent, upper = step > 0.0 ? extent : 0;
    int direction = step > 0.0 ? -1 : 1;
    if (compare(a, band.hi, {lower}) == direction || compare(a, band.lo, {upper}) == -direction)
      return false;
    out.lo = compare(a, band.lo, {lower}) == direction ? preimage(a, lower, band).lo : band.lo;
    out.hi = compare(a, band.hi, {upper}) == -direction ? preimage(a, upper, band).hi : band.hi;
    out = interval(a, out.lo, out.hi);
    return true;
  }
};
struct Row {
  Expansion e, b, c, d;
  __device__ Row(Arena &a, const double nodes[4][2], const double q[2], int k, int cap)
    : e(Expansion::scalar(a, nodes[0][k]).sub(Expansion::scalar(a, q[k]), cap)),
      b(Expansion::scalar(a, nodes[1][k]).sub(Expansion::scalar(a, nodes[0][k]), cap)),
      c(Expansion::scalar(a, nodes[2][k]).sub(Expansion::scalar(a, nodes[0][k]), cap)),
      d(Expansion::scalar(a, nodes[3][k]).sub(Expansion::scalar(a, nodes[1][k]), cap).sub(c, cap)) {}
};
__device__ __noinline__ Expansion cross(const Expansion &ax, const Expansion &ay,
                                 const Expansion &bx, const Expansion &by, int cap) {
  return ax.mul(by, cap).sub(ay.mul(bx, cap), cap);
}
struct Polynomial {
  Expansion a, b, c;
  __device__ explicit Polynomial(Arena &a) : a(Expansion::scalar(a, 0.0, 32)), b(Expansion::scalar(a, 0.0, 48)), c(Expansion::scalar(a, 0.0, 16)) {}
  __device__ Polynomial(const Row &x, const Row &y)
    : a(cross(x.b, y.b, x.d, y.d, 48).add(Expansion::scalar(*x.e.arena, 0), 32)),
      b(cross(x.e, y.e, x.d, y.d, 48).add(cross(x.b, y.b, x.c, y.c, 48), 48)),
      c(cross(x.e, y.e, x.c, y.c, 48).add(Expansion::scalar(*x.e.arena, 0), 16)) {}
  __device__ __noinline__ int discriminant() const {
    return b.mul(b, 4608).sub(a.mul(c, 1024).times_four(), 5632).sign();
  }
  __device__ void positive() { if (a.sign() < 0) { a = a.neg(); b = b.neg(); c = c.neg(); } }
};
struct Branch {
  Polynomial &p;
  bool upper;
  Interval range;
  unsigned updates = 0;
  double hint = NAN;
  __device__ Branch(Polynomial &poly, bool high) : p(poly), upper(high), range{0, 0} {}
  __device__ __noinline__ void initialize() {
    Arena &a = *p.a.arena;
    Interval aa = p.a.round(33), bb = p.b.round(49), cc = p.c.round(17);
    if (a.reason != None || a.exhausted) return;
    double n = fmax(fmax(fabs(bb.lo), fabs(bb.hi)), fmax(fabs(cc.lo), fabs(cc.hi)));
    double magnitude = sum(a, product(a, {n, n}, aa, true), {1, 1}).hi;
    range = interval(a, -magnitude, magnitude);
    propose_hint(aa.lo * 0.5 + aa.hi * 0.5, bb.lo * 0.5 + bb.hi * 0.5,
                 cc.lo * 0.5 + cc.hi * 0.5);
  }
  __device__ void propose_hint(double av, double bv, double cv) {
    double scale = fmax(fabs(av), fmax(fabs(bv), fabs(cv)));
    av /= scale; bv /= scale; cv /= scale;
    double disc = bv * bv - 4.0 * av * cv;
    double q = -0.5 * (bv + copysign(sqrt(disc), bv));
    double h0 = q / av, h1 = cv / q;
    if (h0 > h1) { double t = h0; h0 = h1; h1 = t; }
    double h = upper ? h1 : h0;
    if (isfinite(h) && (p.a.arena->dyadic || h == 0.0 || fabs(h) >= 0x1p-1022)) hint = h;
  }
  __device__ void initialize_local(Interval domain) {
    range = domain;
    int block = 0;
    bool have = false;
    for (const Expansion *v : {&p.a, &p.b, &p.c}) if (v->len) {
      block = have ? max(block, v->exponent(v->len - 1)) : v->exponent(v->len - 1);
      have = true;
    }
    if (have) propose_hint(p.a.approximate_digits(block), p.b.approximate_digits(block),
                           p.c.approximate_digits(block));
  }
  __device__ int order(int value, int derivative) const {
    if (!upper && derivative < 0) return value;
    if (upper && derivative > 0) return -value;
    return upper ? 1 : -1;
  }
  __device__ __noinline__ int compare(double edge) const {
    Arena &a = *p.a.arena;
    auto e = Expansion::scalar(a, edge);
    auto ax = p.a.mul(e, 64);
    auto value = ax.add(p.b, 112).mul(e, 224).add(p.c, 240);
    auto derivative = ax.add(ax, 128).add(p.b, 176);
    return order(value.sign(), derivative.sign());
  }
  __device__ __noinline__ int sign_linear(const Expansion &alpha, const Expansion &beta) const {
    int direction = beta.sign();
    if (!direction) return alpha.sign();
    if (!alpha.sign()) return direction * compare(0.0);
    auto aa = p.a.mul(alpha, 240), bb = p.b.mul(beta, 240);
    auto derivative = bb.sub(aa, 240).sub(aa, 240);
    auto left = aa.sub(bb, 240).mul(alpha, 240);
    auto right = p.c.mul(beta, 240).mul(beta, 240);
    auto value = left.add(right, 240);
    return direction * order(value.sign(), direction * derivative.sign());
  }
  __device__ __noinline__ bool refine(bool use_hint) {
    Arena &a = *p.a.arena;
    if (a.reason != None || a.exhausted) return false;
    if (range.lo == range.hi) return true;
    if (a.refinement_updates) updates = max(updates, a.refinement_updates[upper]);
    if (updates >= 128) { a.reason = WorkLimit; return false; }
    ++updates;
    if (a.refinement_updates) a.refinement_updates[upper] = updates;
    if (use_hint && isfinite(hint)) {
      uint64_t distance = 1ULL << min(updates - 1, 62u);
      Interval before = range;
      uint64_t rh = rank(hint), low = rank(before.lo), high = rank(before.hi);
      for (uint64_t r : {rh < distance ? uint64_t(0) : rh - distance,
          UINT64_MAX - rh < distance ? UINT64_MAX : rh + distance}) {
        double edge = unrank(min(max(r, low), high));
        if (edge <= range.lo || edge >= range.hi || (edge != 0 && fabs(edge) < 0x1p-1022)) continue;
        int c = compare(edge);
        if (a.reason != None || a.exhausted) return false;
        if (c < 0) range.hi = edge;
        else if (c > 0) range.lo = edge;
        else range = interval(a, edge, edge);
      }
      if (before.lo != range.lo || before.hi != range.hi) return true;
    }
    double middle = range.lo * 0.5 + range.hi * 0.5;
    if (a.reason != None || a.exhausted) return false;
    if (middle <= range.lo || middle >= range.hi) { a.reason = Rounding; return false; }
    int c = compare(middle);
    if (a.reason != None || a.exhausted) return false;
    if (c < 0) range.hi = middle;
    else if (c > 0) range.lo = middle;
    else range = interval(a, middle, middle);
    return true;
  }
};

// Reconstructed witnesses retain the original branch range and update count.
// Rebuilding immutable coefficients cannot grant a fresh refinement budget.
struct Witness {
  double nodes[4][2], query[2];
  Axis axes[2];
  Interval domain[2], parameters[2], branch_range;
  uint32_t kind, updates;
};
struct Point {
  Row x, y;
  Polynomial polynomial;
  Branch branch;
  Expansion nu, du, nv, dv;
  const Row *pivot = nullptr, *alternative = nullptr;
  int denominator_sign = 0;
  uint32_t kind;
  Arena &arena;
  __device__ Point(Arena &a, const Witness &w, bool restore = false)
    : x(a, w.nodes, w.query, 0, 16), y(a, w.nodes, w.query, 1, 16),
      polynomial(a), branch(polynomial, w.kind == 3),
      nu(a, 256), du(a, 320), nv(a, 256), dv(a, 320), kind(w.kind), arena(a) {
    if (a.reason != None || a.exhausted) return;
    if (kind != 0) {
      polynomial = Polynomial(x, y);
      if (a.reason != None || a.exhausted) return;
      if (kind >= 2) {
        polynomial.positive();
        // Containment proves the selected branch is inside this finite domain
        // before its enclosure is used; no remote Cauchy bound is needed.
        if (a.dyadic) branch.initialize_local(w.domain[0]);
        else branch.initialize();
      }
    }
    if (restore) { branch.range = w.branch_range; branch.updates = w.updates; }
    if (a.refinement_updates)
      branch.updates = max(branch.updates, a.refinement_updates[branch.upper]);
  }
  __device__ int capacity() const { return kind == 0 ? 352 : 640; }
  __device__ __noinline__ bool recover() {
    if (arena.reason != None || arena.exhausted) return false;
    if (kind == 0) {
      du = cross(x.b, y.b, x.c, y.c, 16);
      if (arena.reason != None || arena.exhausted) return false;
      if (!du.sign()) { arena.reason = Unsupported; return false; }
      nu = cross(x.e, y.e, x.c, y.c, 16).neg();
      nv = cross(x.b, y.b, x.e, y.e, 16).neg();
      if (arena.reason != None || arena.exhausted) return false;
      if (du.sign() < 0) { du = du.neg(); nu = nu.neg(); nv = nv.neg(); }
      dv = Expansion(du);
      for (const Row *r : {&x, &y}) {
        if (r->e.mul(du, 64).add(r->b.mul(nu, 64), 128)
            .add(r->c.mul(nv, 64), 192).sign()) arena.reason = InvalidPrecondition;
      }
    } else if (kind == 1) {
      nu = polynomial.c.neg(); du = Expansion(polynomial.b);
      if (arena.reason != None || arena.exhausted) return false;
      if (!du.sign()) { arena.reason = InvalidPrecondition; return false; }
      auto ex = x.e.mul(du, 256).add(x.b.mul(nu, 256), 256);
      auto hx = x.c.mul(du, 320).add(x.d.mul(nu, 320), 320);
      auto ey = y.e.mul(du, 256).add(y.b.mul(nu, 256), 256);
      auto hy = y.c.mul(du, 320).add(y.d.mul(nu, 320), 320);
      if (arena.reason != None || arena.exhausted) return false;
      if (hx.sign()) { nv = ex.neg(); dv = Expansion(hx); }
      else if (hy.sign()) { nv = ey.neg(); dv = Expansion(hy); }
      else { arena.reason = Unsupported; return false; }
      if (du.sign() < 0) { nu = nu.neg(); du = du.neg(); }
      if (dv.sign() < 0) { nv = nv.neg(); dv = dv.neg(); }
      if (ex.mul(dv, 640).add(hx.mul(nv, 640), 640).sign() ||
          ey.mul(dv, 640).add(hy.mul(nv, 640), 640).sign()) arena.reason = InvalidPrecondition;
    } else {
      for (const Row *r : {&x, &y}) {
        int sign = branch.sign_linear(r->c, r->d);
        if (arena.reason != None || arena.exhausted) return false;
        if (sign) {
          pivot = r; alternative = r == &x ? &y : &x; denominator_sign = sign;
          return true;
        }
      }
      arena.reason = Unsupported;
    }
    return arena.reason == None && !arena.exhausted;
  }
  __device__ __noinline__ int compare_parameter(int k, double edge) const {
    auto e = Expansion::scalar(arena, edge);
    if (kind < 2) {
      const auto &n = k ? nv : nu; const auto &d = k ? dv : du;
      return n.sub(e.mul(d, capacity()), capacity()).sign();
    }
    if (!k) return branch.compare(edge);
    auto alpha = pivot->e.add(e.mul(pivot->c, 4), 6).neg();
    auto beta = pivot->b.add(e.mul(pivot->d, 8), 10).neg();
    return denominator_sign * branch.sign_linear(alpha, beta);
  }
  __device__ __noinline__ int source_sign(int k, const Axis &axis, const Expansion &g) const {
    auto step = Expansion::scalar(arena, axis.step);
    if (kind < 2) {
      return g.mul(k ? dv : du, capacity()).add(step.mul(k ? nv : nu, capacity()), capacity()).sign();
    }
    if (!k) return branch.sign_linear(g, step);
    auto alpha = g.mul(pivot->c, 40).sub(step.mul(pivot->e, 4), 44);
    auto beta = g.mul(pivot->d, 80).sub(step.mul(pivot->b, 4), 84);
    return denominator_sign * branch.sign_linear(alpha, beta);
  }
  __device__ __noinline__ int compare_source(int k, const Axis &axis, Boundary b) const {
    return source_sign(k, axis, axis.difference(arena, b));
  }
  __device__ __noinline__ int compare_coordinate(int k, const Axis &axis, double edge) const {
    return source_sign(k, axis, axis.value(arena, 0).sub(Expansion::scalar(arena, edge), 10));
  }
  __device__ __noinline__ double parameter_hint(int k) const {
    if (kind < 2 || !isfinite(branch.hint)) return NAN;
    if (!k) return branch.hint;
    auto mid = [&](const Expansion &v) { auto b = v.round(5); return b.lo * .5 + b.hi * .5; };
    return -(mid(pivot->e) + mid(pivot->b) * branch.hint) /
      (mid(pivot->c) + mid(pivot->d) * branch.hint);
  }
  __device__ __noinline__ bool enclosures(Interval out[2]) {
    if (kind < 2) {
      out[0] = quotient(nu, du, capacity()); out[1] = quotient(nv, dv, capacity());
      return arena.reason == None && !arena.exhausted;
    }
    while (arena.reason == None && !arena.exhausted) {
      Interval u = branch.range, recovered{};
      bool have = false;
      for (const Row *co : {pivot, alternative}) {
        if (!branch.sign_linear(co->c, co->d)) continue;
        Interval den = sum(arena, co->c.round(5), product(arena, co->d.round(5), u));
        if (den.lo <= 0.0 && den.hi >= 0.0) continue;
        auto endpoint = [&](double v) {
          auto e = Expansion::scalar(arena, v);
          auto num = co->e.neg().add(co->b.neg().mul(e, 4), 6);
          auto d = co->c.add(co->d.mul(e, 8), 10);
          return quotient(num, d, 26);
        };
        auto a = endpoint(u.lo), b = endpoint(u.hi);
        Interval candidate = interval(arena, fmin(a.lo, b.lo), fmax(a.hi, b.hi));
        recovered = have ? interval(arena, fmax(recovered.lo, candidate.lo), fmin(recovered.hi, candidate.hi)) : candidate;
        have = true;
      }
      if (arena.reason != None || arena.exhausted) return false;
      if (have) { out[0] = u; out[1] = recovered; return true; }
      if (!branch.refine(false)) return false;
      if (branch.range.lo == u.lo && branch.range.hi == u.hi) { arena.reason = Rounding; return false; }
    }
    return false;
  }
  __device__ __noinline__ bool contains(const Witness &w) const {
    for (int k = 0; k < 2; ++k) {
      if (compare_parameter(k, w.domain[k].lo) < 0 || compare_parameter(k, w.domain[k].hi) > 0 ||
          compare_source(k, w.axes[k], {0}) < 0 || compare_source(k, w.axes[k], {w.axes[k].extent}) > 0)
        return false;
    }
    return arena.reason == None && !arena.exhausted;
  }
  __device__ void save(Witness &w) const {
    w.kind = kind; w.branch_range = branch.range; w.updates = branch.updates;
  }
};
} // namespace geolocation_inverse
