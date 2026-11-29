// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geolocation_certificate.cuh"
#include "bilinear.cuh"

namespace geolocation_inverse {
__device__ inline double load(const GeolocationField &f, size_t i, size_t j) {
  auto p = static_cast<const char *>(f.data) + j * f.row_stride + i * f.column_stride;
  return f.dtype == 0 ? double(*reinterpret_cast<const float *>(p)) : *reinterpret_cast<const double *>(p);
}
// 0=empty, 1=hole, 2=finite, 3=unresolved. Empty domains need no node reads.
__device__ __noinline__ int cell_impl(Arena &a, const GeolocationGrid &g, size_t i, size_t j,
                          const double query[2], Witness &w) {
  w = Witness{};
  w.query[0] = query[0]; w.query[1] = query[1];
  size_t indices[2] = {i, j}, dims[2] = {g.node_width, g.node_height};
  bool empty = false; uint32_t difficulty = None;
  for (int k = 0; k < 2; ++k) {
    w.axes[k] = {g.offsets[k], g.steps[k], indices[k], k ? g.source_height : g.source_width, g.center != 0};
    double lo = g.center && indices[k] == 0 ? -0.5 : 0.0;
    double hi = indices[k] == dims[k] - 2 ? (g.center ? 1.5 : 2.0) : 1.0;
    bool present = w.axes[k].clip(a, {lo, hi}, w.domain[k]);
    if (a.reason != None) { difficulty = a.reason; a.reason = None; }
    else if (!present) empty = true;
  }
  if (empty) return 0;
  bool hole = false, finite = true;
  for (int n = 0; n < 4; ++n) {
    size_t column = i + (n & 1), row = j + (n >> 1);
    w.nodes[n][0] = load(g.x, column, g.separable ? 0 : row);
    w.nodes[n][1] = load(g.y, g.separable ? row : column, g.separable ? 0 : row);
    hole |= g.has_x_nodata && w.nodes[n][0] == g.x_nodata;
    finite &= isfinite(w.nodes[n][0]) && isfinite(w.nodes[n][1]);
  }
  if (hole) return 1;
  if (!finite) { a.reason = NonFinite; return 3; }
  if (difficulty) { a.reason = difficulty; return 3; }
  return 2;
}
__device__ inline int cell(Arena &a, const GeolocationGrid &g, size_t i, size_t j,
                          const double query[2], Witness &w) {
  return retry_underflow(a, [&] { return cell_impl(a, g, i, j, query, w); });
}
__device__ __noinline__ bool exact_box_miss(Arena &a, const Witness &w) {
  const double zero[2] = {};
  for (int k = 0; k < 2; ++k) {
    Row co(a, w.nodes, zero, k, 4);
    double lo = INFINITY, hi = -INFINITY;
    for (double u : {w.domain[0].lo, w.domain[0].hi}) {
      auto eu = Expansion::scalar(a, u);
      auto bu = co.b.mul(eu, 4), du = co.d.mul(eu, 8);
      for (double v : {w.domain[1].lo, w.domain[1].hi}) {
        auto ev = Expansion::scalar(a, v);
        auto value = co.e.add(bu, 5).add(co.c.mul(ev, 4), 9)
          .add(du.mul(ev, 16), 25).round(26);
        lo = fmin(lo, value.lo); hi = fmax(hi, value.hi);
      }
    }
    if (a.reason != None || a.exhausted) return false;
    if (w.query[k] < lo || w.query[k] > hi) return true;
  }
  return false;
}
__device__ __noinline__ bool box_miss(Arena &a, const Witness &w) {
  BoundsCell c;
  for (int n = 0; n < 4; ++n) for (int k = 0; k < 2; ++k) c.nodes[n][k] = w.nodes[n][k];
  for (int k = 0; k < 2; ++k) { c.parameters[k][0] = w.domain[k].lo; c.parameters[k][1] = w.domain[k].hi; }
  double box[2][2];
  auto reason = world_bounds(c, reinterpret_cast<BoundsSlot *>(a.terms), box);
  if (reason == Underflow) {
    bool saved = a.dyadic;
    a.dyadic = true;
    bool miss = exact_box_miss(a, w);
    a.dyadic = saved;
    a.reason = None;
    return miss;
  }
  if (reason) return false;
  for (int k = 0; k < 2; ++k) if (w.query[k] < box[k][0] || w.query[k] > box[k][1]) return true;
  return false;
}
__device__ __noinline__ int solve_cell_impl(Arena &a, Witness w, Witness roots[2]) {
  int type = 0;
  {
    Point p(a, w);
    if (p.x.d.sign() || p.y.d.sign()) {
      p.polynomial = Polynomial(p.x, p.y);
      if (a.reason != None || a.exhausted) return -1;
      if (!p.polynomial.a.sign()) {
        if (p.polynomial.b.sign()) type = 1;
        else if (p.polynomial.c.sign()) return a.reason == None ? 0 : -1;
        else { a.reason = Unsupported; return -1; }
      } else {
        int d = p.polynomial.discriminant();
        if (a.reason != None || a.exhausted) return -1;
        if (d < 0) return 0;
        if (!d) { a.reason = Unsupported; return -1; }
        type = 2;
      }
    }
    if (a.reason != None || a.exhausted) return -1;
  }
  int count = 0;
  for (int k = 0; k < (type == 2 ? 2 : 1); ++k) {
    w.kind = type + k;
    Point p(a, w);
    if (type == 2) {
      bool outside = p.compare_parameter(0, w.domain[0].lo) < 0 ||
                     p.compare_parameter(0, w.domain[0].hi) > 0;
      if (a.reason != None || a.exhausted) return -1;
      if (outside) continue;
    }
    if (!p.recover()) return -1;
    bool inside = p.contains(w);
    if (a.reason != None || a.exhausted) return -1;
    if (!inside) continue;
    if (!p.enclosures(w.parameters)) return -1;
    p.save(w); roots[count++] = w;
  }
  return count;
}
__device__ inline int solve_cell(Arena &a, Witness w, Witness roots[2]) {
  unsigned updates[2] = {};
  updates[w.kind == 3] = w.updates;
  RefinementScope scope(a, a.refinement_updates ? a.refinement_updates : updates);
  return retry_underflow(a, [&] { return solve_cell_impl(a, w, roots); });
}
// -1=unestablished, 0=proved identical source point, 1=proved distinct.
__device__ __noinline__ int relation_impl(Arena &a, const Witness &x, const Witness &y) {
  int corners[2][2] = {}, differing = 0, fixed = -1;
  for (int k = 0; k < 2; ++k) {
    uint64_t i = x.axes[k].index, j = y.axes[k].index;
    if ((i > j ? i - j : j - i) >= 2) return 1;
  }
  Point p(a, x, true), q(a, y, true);
  if (!p.recover() || !q.recover()) return -1;
  uint32_t difficulty = None;
  for (int k = 0; k < 2; ++k) {
    uint64_t i = x.axes[k].index, j = y.axes[k].index;
    if (i == j) continue;
    bool early_p = i < j;
    corners[early_p ? 0 : 1][k] = 1;
    ++differing; fixed = k;
    int c0 = (early_p ? p : q).compare_parameter(k, 1.0);
    uint32_t r0 = a.reason; a.reason = None;
    int c1 = (early_p ? q : p).compare_parameter(k, 0.0);
    uint32_t r1 = a.reason; a.reason = None;
    if ((!r0 && c0) || (!r1 && c1)) return 1;
    if (r0) difficulty = r0; if (r1) difficulty = r1;
  }
  if (difficulty || fixed < 0) { a.reason = difficulty ? difficulty : InvalidPrecondition; return -1; }
  if (differing == 2) return 0;
  int free = 1 - fixed;
  double endpoints[2][2];
  for (int end = 0; end < 2; ++end) {
    corners[0][free] = corners[1][free] = end;
    int n0 = corners[0][0] + 2 * corners[0][1], n1 = corners[1][0] + 2 * corners[1][1];
    for (int k = 0; k < 2; ++k) {
      if (x.axes[k].index + corners[0][k] != y.axes[k].index + corners[1][k] ||
          x.nodes[n0][k] != y.nodes[n1][k]) { a.reason = InvalidPrecondition; return -1; }
      endpoints[end][k] = x.nodes[n0][k];
    }
  }
  if (endpoints[0][0] != endpoints[1][0] || endpoints[0][1] != endpoints[1][1]) return 0;
  for (double end : {0.0, 1.0}) {
    int c0 = p.compare_parameter(free, end); uint32_t r0 = a.reason; a.reason = None;
    int c1 = q.compare_parameter(free, end); uint32_t r1 = a.reason; a.reason = None;
    if (!r0 && !r1 && !c0 && !c1) return 0;
    if (r0) difficulty = r0; if (r1) difficulty = r1;
  }
  a.reason = difficulty ? difficulty : Unsupported;
  return -1;
}
__device__ inline int relation(Arena &a, const Witness &x, const Witness &y) {
  return retry_underflow(a, [&] { return relation_impl(a, x, y); });
}
struct Footprint { uint64_t lower, upper, mapped; bool equality; Boundary edge; };
__device__ __noinline__ Footprint footprint(Point &p, int k, const Axis &axis, bool bilinear, double hint) {
  Arena &a = p.arena;
  uint64_t lo = 0, hi = axis.extent;
  if (isfinite(hint) && hint >= 0.0 && hint < double(hi)) {
    uint64_t candidate = uint64_t(floor(hint));
    int c = p.compare_source(k, axis, {candidate});
    uint32_t r = a.reason; a.reason = None;
    int d = p.compare_source(k, axis, {candidate + 1});
    uint32_t s = a.reason; a.reason = None;
    if (!r && !s && c >= 0 && d < 0) { lo = candidate; hi = candidate + 1; }
  }
  while (hi - lo > 1 && a.reason == None && !a.exhausted) {
    uint64_t middle = lo + (hi - lo) / 2;
    if (p.compare_source(k, axis, {middle}) < 0) hi = middle; else lo = middle;
  }
  bool integer_equal = p.compare_source(k, axis, {lo}) == 0;
  if (!bilinear) return {lo, lo, lo, integer_equal, {lo}};
  int half = p.compare_source(k, axis, {lo, true});
  if (!half) return {lo, lo, lo, true, {lo, true}};
  if (half < 0) return {lo ? lo - 1 : 0, lo, lo, integer_equal, {lo}};
  return {lo, min(lo + 1, axis.extent - 1), lo, integer_equal, {lo}};
}
__device__ __noinline__ bool materialize(Point &p, int k, const Axis &axis, Interval source,
                                  const Footprint &fp, bool bilinear, double hint,
                                  bool can_search, double &coordinate, Interval &certified,
                                  bool geometry = false) {
  Arena &a = p.arena;
  uint32_t difficulty = None;
  // Registration cancellation can bracket zero without making its parameter
  // representable. Comparing the origin avoids subnormal representation
  // trials; equality supplies an exact singleton.
  if (geometry && source.lo <= 0.0 && source.hi >= 0.0) {
    int c = p.compare_coordinate(k,axis,0.0);
    if (a.reason != None || a.exhausted) return false;
    if (!c) source = interval(a,0.0,0.0);
    else if (c < 0) source.hi = 0.0;
    else source.lo = 0.0;
  }
  for (unsigned search = 0; search < 64 && a.reason == None && !a.exhausted; ++search) {
    double middle = source.lo * 0.5 + source.hi * 0.5;
    int trial = 0;
    for (double value : {hint, middle, source.lo, source.hi}) {
      bool is_hint = trial++ == 0;
      if (!isfinite(value) || (!geometry && (value < 0.0 || value >= double(axis.extent) ||
          (!bilinear && value >= 0x1p63)))) continue;
      Interval bound = source;
      if (value == 0.0 && bound.lo != bound.hi) continue;
      if (bound.lo == bound.hi) {
        if (value != bound.lo) continue;
      } else {
        double lo = adjacent(a, value, -1), hi = adjacent(a, value, 1);
        if (a.reason != None) return false;
        if (bound.lo < lo || bound.hi > hi) {
          if (!is_hint && !can_search) continue;
          int l = p.compare_coordinate(k, axis, lo); uint32_t rl = a.reason; a.reason = None;
          int h = p.compare_coordinate(k, axis, hi); uint32_t rh = a.reason; a.reason = None;
          if (rl || rh) { if (!difficulty) difficulty = rl ? rl : rh; continue; }
          if (l < 0 || h > 0) continue;
          bound = interval(a, fmax(bound.lo, lo), fmin(bound.hi, hi));
        }
      }
      if (geometry) { coordinate = value; certified = bound; return true; }
      uint64_t lower, upper;
      if (bilinear) {
        size_t l, h; double weight;
        if (!cugeo_raster_sampling::bilinear_axis(value, size_t(axis.extent), l, h, weight)) {
          a.reason = Rounding; return false;
        }
        lower = l; upper = h;
      } else lower = upper = uint64_t(floor(value));
      if (lower == fp.lower && upper == fp.upper && uint64_t(floor(value)) == fp.mapped) {
        coordinate = value; certified = bound; return true;
      }
    }
    if (!can_search || (!geometry && source.lo < 0.0)) break;
    auto lo = rank(source.lo), hi = rank(source.hi);
    if (hi <= lo + 1) break;
    double edge = unrank(lo + (hi - lo) / 2);
    int c = p.compare_coordinate(k, axis, edge);
    if (!c) source = interval(a, edge, edge);
    else if (c < 0) source.hi = edge; else source.lo = edge;
  }
  if (a.reason == None) a.reason = difficulty ? difficulty : Rounding;
  return false;
}
__device__ __noinline__ uint8_t complete_impl(Arena &a, Witness w, bool bilinear, double out[2], Interval bounds[2],
                                       bool geometry = false) {
  Point p(a, w, true);
  if (!p.recover()) return 3;
  for (int k = 0; !geometry && k < 2; ++k) {
    if (p.compare_source(k, w.axes[k], {0}) < 0 || p.compare_source(k, w.axes[k], {w.axes[k].extent}) >= 0)
      return a.reason == None && !a.exhausted ? 1 : 3;
  }
  if (a.reason != None || a.exhausted) return 3;
  Footprint feet[2]; double hints[2];
  for (int k = 0; k < 2; ++k) {
    double h = p.parameter_hint(k);
    // Hints are optional proposals. A failed hint conversion grants no proof.
    uint32_t r = a.reason; a.reason = None;
    if (!r && isfinite(h)) {
      auto b = w.axes[k].bounds(a, {h, h});
      hints[k] = a.reason == None ? b.lo * .5 + b.hi * .5 : NAN;
      a.reason = None;
    } else hints[k] = NAN;
    feet[k] = geometry ? Footprint{} : footprint(p, k, w.axes[k], bilinear, hints[k]);
    if (a.reason != None || a.exhausted) return 3;
  }
  while (!a.exhausted) {
    bool success = true;
    for (int k = 0; k < 2; ++k) {
      Interval source;
      if (feet[k].equality) {
        auto exact = integer(a, feet[k].edge.integer)
          .add(Expansion::scalar(a, feet[k].edge.half ? .5 : 0.0), 3).round(4);
        if (exact.lo != exact.hi) { a.reason = Rounding; success = false; break; }
        source = exact;
      } else {
        source = w.axes[k].bounds(a, w.parameters[k]);
        if (!geometry)
          source = interval(a, fmax(source.lo, 0.0), fmin(source.hi, double(w.axes[k].extent)));
      }
      if (a.reason != None) { success = false; break; }
      bool can_prove = p.kind < 2 || w.parameters[0].lo == w.parameters[0].hi;
      if (!can_prove) {
        double next = adjacent(a, w.parameters[0].lo, 1);
        can_prove = a.reason == None && next >= w.parameters[0].hi;
        // This optional representability test grants no new interval or sign.
        // Its failure disables representation search, not hint certification.
        a.reason = None;
      }
      if (!materialize(p, k, w.axes[k], source, feet[k], bilinear, hints[k], can_prove || geometry, out[k], bounds[k], geometry)) {
        success = false; break;
      }
    }
    if (success && a.reason == None && !a.exhausted) return 0;
    if (a.reason != Rounding || p.kind < 2) return 3;
    a.reason = None;
    if (!p.branch.refine(true)) return 3;
    Interval next[2];
    if (!p.enclosures(next)) return 3;
    bool changed = false;
    for (int k = 0; k < 2; ++k) {
      next[k] = interval(a, fmax(w.parameters[k].lo, next[k].lo), fmin(w.parameters[k].hi, next[k].hi));
      changed |= w.parameters[k].lo != next[k].lo || w.parameters[k].hi != next[k].hi;
      w.parameters[k] = next[k];
    }
    if (!changed) { a.reason = Rounding; return 3; }
  }
  return 3;
}
__device__ inline uint8_t complete(Arena &a, Witness w, bool bilinear, double out[2], Interval bounds[2],
                                   bool geometry = false) {
  unsigned updates[2] = {};
  updates[w.kind == 3] = w.updates;
  RefinementScope scope(a, a.refinement_updates ? a.refinement_updates : updates);
  return retry_underflow(a, [&] { return complete_impl(a, w, bilinear, out, bounds, geometry); });
}
__device__ __noinline__ uint8_t query(Arena &a, const GeolocationGrid &g, const double q[2],
                               bool bilinear, double out[2], Interval bounds[2]) {
  if (!isfinite(q[0]) || !isfinite(q[1])) { a.reason = NonFinite; return 3; }
  Witness representative{};
  bool present = false; uint32_t uncertainty = None;
  for (size_t j = 0; j + 1 < g.node_height; ++j) for (size_t i = 0; i + 1 < g.node_width; ++i) {
    a.reason = None;
    Witness candidate{}, roots[2];
    int type = cell(a, g, i, j, q, candidate);
    if (a.exhausted) return 3;
    if (type < 2) continue;
    if (type == 3) { uncertainty = a.reason; continue; }
    if (box_miss(a, candidate)) continue;
    int n = solve_cell(a, candidate, roots);
    if (a.exhausted) return 3;
    if (n < 0) { uncertainty = a.reason; continue; }
    if (n == 2) { a.classification = 2; return 3; }
    if (!n) continue;
    if (present) {
      int r = relation(a, representative, roots[0]);
      if (r > 0) { a.classification = 2; return 3; }
      if (r < 0) uncertainty = a.reason;
    } else { representative = roots[0]; present = true; }
  }
  if (uncertainty) { a.reason = uncertainty; return 3; }
  a.reason = None;
  if (!present) { a.classification = 1; return 1; }
  uint8_t status = complete(a, representative, bilinear, out, bounds);
  a.classification = status == 0 ? 0 : status == 1 ? 3 : 4;
  return status;
}
} // namespace geolocation_inverse
