// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inverse.h"
#include "candidate_index.cuh"

#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda/atomic>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <vector>

static_assert(sizeof(cugeo_local_inverse_cell) == 200, "C cell layout");

struct cugeo_local_inverse_grid {
  cugeo_local_inverse_cell* cells = nullptr;
  size_t cell_count = 0;
  void* index_storage = nullptr;
  CandidateIndex index = {};
  size_t device_bytes = 0;
  size_t temporary_device_bytes = 0;
  size_t stream_synchronizations = 1;
  bool indexed = false;
  CUcontext context = nullptr;
  cudaStream_t stream = nullptr;
};

namespace {

size_t build_nodes(const cugeo_local_inverse_cell* cells,
                   const std::vector<size_t>& ids, size_t begin, size_t end,
                   std::vector<CandidateNode>& nodes) {
  size_t here = nodes.size();
  nodes.push_back({});
  CandidateNode node = {};
  node.cell = SIZE_MAX;
  if (end - begin == 1) {
    node.cell = ids[begin];
    for (int k = 0; k < 2; ++k) {
      node.lo[k] = cells[node.cell].world_lo[k];
      node.hi[k] = cells[node.cell].world_hi[k];
    }
  } else {
    size_t middle = begin + (end - begin) / 2;
    size_t left = build_nodes(cells, ids, begin, middle, nodes);
    size_t right = build_nodes(cells, ids, middle, end, nodes);
    for (int k = 0; k < 2; ++k) {
      // Selecting existing outward endpoints introduces no rounded exclusion.
      node.lo[k] = std::min(nodes[left].lo[k], nodes[right].lo[k]);
      node.hi[k] = std::max(nodes[left].hi[k], nodes[right].hi[k]);
    }
  }
  node.end = nodes.size();
  nodes[here] = node;
  return here;
}

constexpr double arithmetic_guard = 0x1p-94;

struct DD {
  double hi, lo;
  __device__ DD(double h = 0.0, double l = 0.0) : hi(h), lo(l) {}
};

__device__ DD sum(double a, double b) {
  double s = a + b;
  double v = s - a;
  return DD(s, (a - (s - v)) + (b - v));
}

__device__ DD add(DD a, DD b) {
  DD s = sum(a.hi, b.hi);
  DD t = sum(a.lo, b.lo);
  DD u = sum(s.hi, s.lo + t.hi);
  return sum(u.hi, u.lo + t.lo);
}

__device__ DD neg(DD a) { return DD(-a.hi, -a.lo); }
__device__ DD sub(DD a, DD b) { return add(a, neg(b)); }

__device__ DD mul(DD a, DD b) {
  double p = a.hi * b.hi;
  // Explicit RN FMA recovers the product residual with contraction disabled.
  double e = __fma_rn(a.hi, b.hi, -p);
  return sum(p, ((e + a.hi * b.lo) + a.lo * b.hi) + a.lo * b.lo);
}

__device__ DD div(DD a, DD b) {
  double q = a.hi / b.hi;
  DD r = sub(a, mul(b, DD(q)));
  double t = r.hi / b.hi;
  DD v = sum(q, t);
  r = sub(a, mul(b, v));
  return add(v, DD(r.hi / b.hi));
}

__device__ DD cross(DD ax, DD ay, DD bx, DD by) {
  return sub(mul(ax, by), mul(ay, bx));
}

__device__ double mag(DD a) { return fabs(a.hi) + fabs(a.lo); }
__device__ bool finite(DD a) { return isfinite(a.hi) && isfinite(a.lo); }
__device__ int sign(DD a) {
  return a.hi > 0.0 ? 1 : a.hi < 0.0 ? -1 : a.lo > 0.0 ? 1 : a.lo < 0.0 ? -1 : 0;
}
__device__ DD scale(DD a, int exponent) {
  return DD(scalbn(a.hi, exponent), scalbn(a.lo, exponent));
}
__device__ DD integer(uint64_t a) {
  return sum(double(a >> 32) * 4294967296.0, double(uint32_t(a)));
}

/* Small exact expansions serve boundary equality and cancellation predicates.
 * A failed error-free transform supplies uncertainty, never an equality. */
struct Expansion {
  double value[64];
  int count;
  bool valid;
  __device__ Expansion() : count(0), valid(true) {}
  __device__ void grow(double x) {
    if (!isfinite(x) || (x != 0.0 && fabs(x) < DBL_MIN)) {
      valid = false;
      return;
    }
    int n = 0;
    for (int i = 0; i < count; ++i) {
      DD t = sum(x, value[i]);
      if (!finite(t) || (t.lo != 0.0 && fabs(t.lo) < DBL_MIN)) valid = false;
      if (t.lo != 0.0) value[n++] = t.lo;
      x = t.hi;
    }
    if (x != 0.0) {
      if (n == 64) { valid = false; return; }
      value[n++] = x;
    }
    count = n;
  }
  __device__ int direction() const {
    return count == 0 ? 0 : value[count - 1] > 0.0 ? 1 : -1;
  }
};

__device__ Expansion difference(double a, double b, int exponent = 0) {
  Expansion r;
  DD d = sum(a, -b);
  r.grow(scalbn(d.lo, exponent));
  r.grow(scalbn(d.hi, exponent));
  if ((d.lo != 0.0 && scalbn(d.lo, exponent) == 0.0) ||
      (d.hi != 0.0 && scalbn(d.hi, exponent) == 0.0)) r.valid = false;
  return r;
}

__device__ void product_add(Expansion& out, const Expansion& a,
                            const Expansion& b, double direction) {
  out.valid = out.valid && a.valid && b.valid;
  for (int i = 0; i < a.count; ++i) {
    for (int j = 0; j < b.count; ++j) {
      double p = a.value[i] * b.value[j];
      double e = __fma_rn(a.value[i], b.value[j], -p);
      if ((a.value[i] != 0.0 && b.value[j] != 0.0 &&
           (p == 0.0 || fabs(p) < 0x1p-968)) ||
          (e != 0.0 && fabs(e) < DBL_MIN)) out.valid = false;
      out.grow(direction * e);
      out.grow(direction * p);
    }
  }
}

__device__ __noinline__ int edge_orientation(const double a[2], const double b[2],
                                 double qx, double qy, bool& valid) {
  Expansion ax = difference(b[0], a[0]);
  Expansion ay = difference(b[1], a[1]);
  Expansion bx = difference(qx, a[0]);
  Expansion by = difference(qy, a[1]);
  Expansion out;
  product_add(out, ax, by, 1.0);
  product_add(out, ay, bx, -1.0);
  valid = out.valid;
  return out.direction();
}

struct Model {
  DD e[2], b[2], c[2], d[2];
  int exponent[2];
};

__device__ bool model(const cugeo_local_inverse_cell& cell, double qx,
                      double qy, Model& m) {
  double query[2] = {qx, qy};
  for (int k = 0; k < 2; ++k) {
    for (int j = 0; j < 4; ++j)
      if (!isfinite(cell.nodes[j][k]) ||
          (cell.nodes[j][k] != 0.0 && fabs(cell.nodes[j][k]) < DBL_MIN)) return false;
    m.e[k] = sum(cell.nodes[0][k], -query[k]);
    m.b[k] = sum(cell.nodes[1][k], -cell.nodes[0][k]);
    m.c[k] = sum(cell.nodes[2][k], -cell.nodes[0][k]);
    m.d[k] = sub(sum(cell.nodes[3][k], -cell.nodes[1][k]), m.c[k]);
    double maximum = fmax(fmax(mag(m.e[k]), mag(m.b[k])),
                          fmax(mag(m.c[k]), mag(m.d[k])));
    if (!isfinite(maximum)) return false;
    int exponent = maximum == 0.0 ? 0 : ilogb(maximum);
    m.exponent[k] = -exponent;
    DD* values[] = {&m.e[k], &m.b[k], &m.c[k], &m.d[k]};
    for (int j = 0; j < 4; ++j) {
      DD original = *values[j];
      *values[j] = scale(original, -exponent);
      if (!finite(*values[j]) ||
          (original.hi != 0.0 && values[j]->hi == 0.0) ||
          (original.lo != 0.0 && values[j]->lo == 0.0)) return false;
    }
  }
  return true;
}

__device__ Expansion component(const cugeo_local_inverse_cell& cell,
                               int k, int part, double q, int exponent) {
  if (part == 0) return difference(cell.nodes[0][k], q, exponent);
  if (part == 1) return difference(cell.nodes[1][k], cell.nodes[0][k], exponent);
  if (part == 2) return difference(cell.nodes[2][k], cell.nodes[0][k], exponent);
  Expansion a = difference(cell.nodes[3][k], cell.nodes[1][k], exponent);
  Expansion b = difference(cell.nodes[2][k], cell.nodes[0][k], exponent);
  a.valid = a.valid && b.valid;
  for (int j = 0; j < b.count; ++j) a.grow(-b.value[j]);
  return a;
}

__device__ void exact_cross_add(Expansion& out,
                                const cugeo_local_inverse_cell& cell,
                                const Model& m, int a, int b, double qx, double qy) {
  Expansion ax = component(cell, 0, a, qx, m.exponent[0]);
  Expansion ay = component(cell, 1, a, qy, m.exponent[1]);
  Expansion bx = component(cell, 0, b, qx, m.exponent[0]);
  Expansion by = component(cell, 1, b, qy, m.exponent[1]);
  product_add(out, ax, by, 1.0);
  product_add(out, ay, bx, -1.0);
}

__device__ __noinline__ bool exact_coefficient_sign(const cugeo_local_inverse_cell& cell,
                                                   const Model& m, int coefficient,
                                                   double qx, double qy, int& direction) {
  Expansion exact;
  if (coefficient == 0) exact_cross_add(exact, cell, m, 1, 3, qx, qy);
  if (coefficient == 1) {
    exact_cross_add(exact, cell, m, 0, 3, qx, qy);
    exact_cross_add(exact, cell, m, 1, 2, qx, qy);
  }
  if (coefficient == 2) exact_cross_add(exact, cell, m, 0, 2, qx, qy);
  direction = exact.direction();
  return exact.valid;
}

__device__ bool coefficient_sign(const cugeo_local_inverse_cell& cell,
                                  const Model& m, int coefficient, DD value,
                                  double permanent, double qx, double qy,
                                  int& direction) {
  if (fabs(value.hi) > arithmetic_guard * permanent) {
    direction = sign(value);
    return true;
  }
  // Nonzero coefficients lost inside the DD error bound need stronger roots.
  return exact_coefficient_sign(cell, m, coefficient, qx, qy, direction) && direction == 0;
}

__device__ Expansion scaled_component(const cugeo_local_inverse_cell& cell,
                                      const Model& m, int axis, int part,
                                      double q, double factor) {
  Expansion coefficient = component(cell, axis, part, q, m.exponent[axis]);
  Expansion scalar, out;
  scalar.grow(factor);
  product_add(out, coefficient, scalar, 1.0);
  return out;
}

__device__ __noinline__ bool fixed_parameter_query(const cugeo_local_inverse_cell& cell,
                                                   const Model& m, int fixed,
                                                   double parameter, double qx, double qy) {
  Expansion base[2], direction[2];
  double query[2] = {qx, qy};
  for (int k = 0; k < 2; ++k) {
    base[k] = component(cell, k, 0, query[k], m.exponent[k]);
    direction[k] = component(cell, k, fixed == 0 ? 2 : 1, query[k], m.exponent[k]);
    Expansion t = scaled_component(cell, m, k, fixed == 0 ? 1 : 2, query[k], parameter);
    base[k].valid = base[k].valid && t.valid;
    for (int j = 0; j < t.count; ++j) base[k].grow(t.value[j]);
    t = scaled_component(cell, m, k, 3, query[k], parameter);
    direction[k].valid = direction[k].valid && t.valid;
    for (int j = 0; j < t.count; ++j) direction[k].grow(t.value[j]);
  }
  Expansion determinant;
  product_add(determinant, base[0], direction[1], 1.0);
  product_add(determinant, base[1], direction[0], -1.0);
  return determinant.valid && determinant.direction() == 0 &&
      (direction[0].direction() != 0 || direction[1].direction() != 0);
}

__device__ __noinline__ bool rational_source_query(const cugeo_local_inverse_cell& cell,
                                                   const Model& m, int fixed, double edge,
                                                   double qx, double qy) {
  int k = fixed;
  int exponent = -ilogb(fabs(cell.source_step[k]));
  Expansion index, denominator, numerator;
  index.grow(double(cell.index[k] >> 32) * 4294967296.0);
  index.grow(double(uint32_t(cell.index[k])));
  index.grow(cell.center ? 0.5 : 0.0);
  denominator.grow(scalbn(cell.source_step[k], exponent));
  numerator = difference(edge, cell.source_offset[k], exponent);
  product_add(numerator, index, denominator, -1.0);
  if (!numerator.valid || !denominator.valid) return false;
  Expansion base[2], direction[2];
  double query[2] = {qx, qy};
  for (int axis = 0; axis < 2; ++axis) {
    Expansion e = component(cell, axis, 0, query[axis], m.exponent[axis]);
    product_add(base[axis], e, denominator, 1.0);
    Expansion b = component(cell, axis, fixed == 0 ? 1 : 2, query[axis], m.exponent[axis]);
    product_add(base[axis], b, numerator, 1.0);
    Expansion c = component(cell, axis, fixed == 0 ? 2 : 1, query[axis], m.exponent[axis]);
    product_add(direction[axis], c, denominator, 1.0);
    Expansion d = component(cell, axis, 3, query[axis], m.exponent[axis]);
    product_add(direction[axis], d, numerator, 1.0);
  }
  Expansion determinant;
  product_add(determinant, base[0], direction[1], 1.0);
  product_add(determinant, base[1], direction[0], -1.0);
  return determinant.valid && determinant.direction() == 0 &&
      (direction[0].direction() != 0 || direction[1].direction() != 0);
}

struct Root {
  DD uv[2];
  DD source[2];
  size_t cell;
  unsigned boundary[2];
  double error[2];
};

__device__ DD evaluate(const Model& m, int k, DD u, DD v) {
  return add(add(m.e[k], mul(m.b[k], u)),
             mul(add(m.c[k], mul(m.d[k], u)), v));
}

__device__ bool refine(const Model& m, Root& r) {
  for (int iteration = 0; iteration < 2; ++iteration) {
    DD u = r.uv[0], v = r.uv[1];
    DD j00 = add(m.b[0], mul(m.d[0], v));
    DD j10 = add(m.b[1], mul(m.d[1], v));
    DD j01 = add(m.c[0], mul(m.d[0], u));
    DD j11 = add(m.c[1], mul(m.d[1], u));
    DD determinant = cross(j00, j10, j01, j11);
    double permanent = mag(j00) * mag(j11) + mag(j10) * mag(j01);
    if (!finite(determinant) || fabs(determinant.hi) <= arithmetic_guard * permanent)
      return false;
    DD fx = evaluate(m, 0, u, v), fy = evaluate(m, 1, u, v);
    DD du = div(cross(fx, fy, j01, j11), determinant);
    DD dv = div(cross(j00, j10, fx, fy), determinant);
    r.uv[0] = sub(u, du);
    r.uv[1] = sub(v, dv);
    if (!finite(r.uv[0]) || !finite(r.uv[1])) return false;
    double nu = mag(r.uv[0]), nv = mag(r.uv[1]);
    double sx = mag(m.e[0]) + mag(m.b[0]) * nu +
                (mag(m.c[0]) + mag(m.d[0]) * nu) * nv;
    double sy = mag(m.e[1]) + mag(m.b[1]) * nu +
                (mag(m.c[1]) + mag(m.d[1]) * nu) * nv;
    r.error[0] = arithmetic_guard * (sx * mag(j11) + sy * mag(j01)) / fabs(determinant.hi);
    r.error[1] = arithmetic_guard * (sx * mag(j10) + sy * mag(j00)) / fabs(determinant.hi);
    if (!isfinite(r.error[0]) || !isfinite(r.error[1])) return false;
  }
  for (int k = 0; k < 2; ++k) {
    double u = mag(r.uv[0]), v = mag(r.uv[1]);
    double permanent = mag(m.e[k]) + mag(m.b[k]) * u +
                       (mag(m.c[k]) + mag(m.d[k]) * u) * v;
    if (mag(evaluate(m, k, r.uv[0], r.uv[1])) > arithmetic_guard * permanent)
      return false;
  }
  return true;
}

__device__ bool snap_boundary(const cugeo_local_inverse_cell& cell,
                              double qx, double qy, Root& root) {
  for (int k = 0; k < 2; ++k) {
    root.boundary[k] = 0;
    for (int end = 0; end < 2; ++end) {
      DD distance = sub(root.uv[k], DD(double(end)));
      if (mag(distance) > root.error[k]) continue;
      int first = k == 0 ? end : 2 * end;
      int last = k == 0 ? end + 2 : 2 * end + 1;
      bool valid;
      int direction = edge_orientation(cell.nodes[first], cell.nodes[last], qx, qy, valid);
      if (!valid) return false;
      if (direction != 0) continue;
      double dx = cell.nodes[last][0] - cell.nodes[first][0];
      double dy = cell.nodes[last][1] - cell.nodes[first][1];
      int component = fabs(dx) >= fabs(dy) ? 0 : 1;
      DD denominator = sum(cell.nodes[last][component], -cell.nodes[first][component]);
      if (sign(denominator) == 0) return false;
      DD numerator = sum(component == 0 ? qx : qy, -cell.nodes[first][component]);
      root.uv[k] = DD(double(end));
      root.uv[1 - k] = div(numerator, denominator);
      root.boundary[k] = 1u << end;
    }
  }
  return true;
}

// -1 is excluded, 0 requires stronger numerics, 1 is admitted.
__device__ int membership(const cugeo_local_inverse_cell& cell, const Model& m,
                          double qx, double qy, Root& root) {
  for (int k = 0; k < 2; ++k) {
    DD lower = sub(root.uv[k], DD(cell.parameter_lo[k]));
    DD upper = sub(root.uv[k], DD(cell.parameter_hi[k]));
    double error = root.error[k];
    if (lower.hi < -error || upper.hi > error) return -1;
    for (int end = 0; end < 2; ++end) {
      double edge = end == 0 ? cell.parameter_lo[k] : cell.parameter_hi[k];
      if (mag(sub(root.uv[k], DD(edge))) > error) continue;
      if (root.boundary[k] && sign(sub(root.uv[k], DD(edge))) == 0) continue;
      if (!fixed_parameter_query(cell, m, k, edge, qx, qy)) return 0;
      root.uv[k] = DD(edge);
      root.boundary[k] |= 4;
    }
    DD parameter = add(add(integer(cell.index[k]), DD(cell.center ? 0.5 : 0.0)), root.uv[k]);
    root.source[k] = add(DD(cell.source_offset[k]), mul(DD(cell.source_step[k]), parameter));
    if (!finite(root.source[k]) || !isfinite(cell.source_step[k]) ||
        cell.source_step[k] == 0.0) return 0;
    if (fabs(root.source[k].hi) >= 0x1p52 && root.source[k].lo != 0.0) return 0;
    DD hi = sub(root.source[k], integer(cell.source_extent[k]));
    double source_error = error * fabs(cell.source_step[k]) +
                          arithmetic_guard * (fabs(cell.source_offset[k]) +
                          fabs(cell.source_step[k]) * mag(parameter));
    if (!isfinite(source_error)) return 0;
    if (root.source[k].hi < -source_error || hi.hi > source_error) return -1;
    double edge = nearbyint(root.source[k].hi * 2.0) * 0.5;
    if (mag(sub(root.source[k], DD(edge))) <= source_error) {
      if (!rational_source_query(cell, m, k, edge, qx, qy)) return 0;
      root.source[k] = DD(edge);
    }
  }
  return 1;
}

__device__ bool same_root(const cugeo_local_inverse_cell* cells,
                          const Root& a, const Root& b) {
  const auto& ca = cells[a.cell];
  const auto& cb = cells[b.cell];
  if (a.cell == b.cell) return false;
  unsigned differing = 0;
  int fixed = -1;
  unsigned corner_a[2] = {0, 0}, corner_b[2] = {0, 0};
  for (int k = 0; k < 2; ++k) {
    uint64_t ia = ca.index[k], ib = cb.index[k];
    if (ia == ib) continue;
    ++differing;
    fixed = k;
    if (ia < ib) {
      if (ib - ia != 1 || !(a.boundary[k] & 2) || !(b.boundary[k] & 1)) return false;
      corner_a[k] = 1;
    } else {
      if (ia - ib != 1 || !(a.boundary[k] & 1) || !(b.boundary[k] & 2)) return false;
      corner_b[k] = 1;
    }
  }
  if (differing == 2) return true;
  if (fixed < 0) return false;
  int free = 1 - fixed;
  double ends[2][2];
  for (int j = 0; j < 2; ++j) {
    corner_a[free] = corner_b[free] = unsigned(j);
    unsigned na = corner_a[0] + 2 * corner_a[1];
    unsigned nb = corner_b[0] + 2 * corner_b[1];
    for (int k = 0; k < 2; ++k) {
      if (ca.nodes[na][k] != cb.nodes[nb][k]) return false;
      ends[j][k] = ca.nodes[na][k];
    }
  }
  return ends[0][0] != ends[1][0] || ends[0][1] != ends[1][1];
}

struct CellRoots {
  Root root[2];
  int count;
  bool unresolved;
  bool continuum;
};

// 0 needs stronger handling, 1 is absent, 2 establishes a continuum.
__device__ int free_axis(const cugeo_local_inverse_cell& cell, double qx, double qy) {
  bool independent[2] = {true, true};
  for (int k = 0; k < 2; ++k) {
    independent[0] = independent[0] && cell.nodes[0][k] == cell.nodes[1][k] &&
                     cell.nodes[2][k] == cell.nodes[3][k];
    independent[1] = independent[1] && cell.nodes[0][k] == cell.nodes[2][k] &&
                     cell.nodes[1][k] == cell.nodes[3][k];
  }
  if (!independent[0] && !independent[1]) return 0;
  DD parameters[2];
  double errors[2];
  for (int k = 0; k < 2; ++k) {
    parameters[k] = DD(cell.parameter_lo[k] * 0.5 + cell.parameter_hi[k] * 0.5);
    errors[k] = arithmetic_guard * (1.0 + mag(parameters[k]));
  }
  int free = independent[0] ? 0 : 1;
  if (independent[0] && independent[1]) {
    if (cell.nodes[0][0] != qx || cell.nodes[0][1] != qy) return 1;
    if (cell.parameter_lo[free] == cell.parameter_hi[free]) free = 1 - free;
  } else {
    int end = free == 0 ? 2 : 1;
    bool valid;
    int direction = edge_orientation(cell.nodes[0], cell.nodes[end], qx, qy, valid);
    if (!valid) return 0;
    if (direction != 0) return 1;
    DD dx = sum(cell.nodes[end][0], -cell.nodes[0][0]);
    DD dy = sum(cell.nodes[end][1], -cell.nodes[0][1]);
    int k = mag(dx) >= mag(dy) ? 0 : 1;
    DD denominator = k == 0 ? dx : dy;
    DD numerator = sum(k == 0 ? qx : qy, -cell.nodes[0][k]);
    parameters[1 - free] = div(numerator, denominator);
    errors[1 - free] = arithmetic_guard *
        (mag(numerator) + mag(denominator) * mag(parameters[1 - free])) / mag(denominator);
  }
  if (cell.parameter_lo[free] >= cell.parameter_hi[free]) return 0;
  for (int k = 0; k < 2; ++k) {
    DD p = parameters[k];
    double error = errors[k];
    if (!finite(p) || !isfinite(error)) return 0;
    if (sub(p, DD(cell.parameter_lo[k])).hi < -error ||
        sub(p, DD(cell.parameter_hi[k])).hi > error) return 1;
    if (sub(p, DD(cell.parameter_lo[k])).hi <= error ||
        sub(p, DD(cell.parameter_hi[k])).hi >= -error) return 0;
    DD position = add(add(integer(cell.index[k]), DD(cell.center ? 0.5 : 0.0)), p);
    DD source = add(DD(cell.source_offset[k]), mul(DD(cell.source_step[k]), position));
    double bound = error * fabs(cell.source_step[k]) + arithmetic_guard *
        (fabs(cell.source_offset[k]) + fabs(cell.source_step[k]) * mag(position));
    if (!finite(source) || !isfinite(bound)) return 0;
    if (source.hi < -bound || sub(source, integer(cell.source_extent[k])).hi > bound) return 1;
    if (source.hi <= bound || sub(source, integer(cell.source_extent[k])).hi >= -bound) return 0;
  }
  return 2;
}

__device__ __noinline__ CellRoots solve(const cugeo_local_inverse_cell& cell, size_t index,
                           double qx, double qy) {
  CellRoots out;
  out.count = 0;
  out.unresolved = false;
  out.continuum = false;
  Model m;
  if (!model(cell, qx, qy, m)) { out.unresolved = true; return out; }
  DD aa = cross(m.b[0], m.b[1], m.d[0], m.d[1]);
  DD bb = add(cross(m.e[0], m.e[1], m.d[0], m.d[1]),
              cross(m.b[0], m.b[1], m.c[0], m.c[1]));
  DD cc = cross(m.e[0], m.e[1], m.c[0], m.c[1]);
  double ap = mag(m.b[0]) * mag(m.d[1]) + mag(m.b[1]) * mag(m.d[0]);
  double bp = mag(m.e[0]) * mag(m.d[1]) + mag(m.e[1]) * mag(m.d[0]) +
              mag(m.b[0]) * mag(m.c[1]) + mag(m.b[1]) * mag(m.c[0]);
  double cp = mag(m.e[0]) * mag(m.c[1]) + mag(m.e[1]) * mag(m.c[0]);
  int sa, sb, sc;
  if (!coefficient_sign(cell, m, 0, aa, ap, qx, qy, sa) ||
      !coefficient_sign(cell, m, 1, bb, bp, qx, qy, sb) ||
      !coefficient_sign(cell, m, 2, cc, cp, qx, qy, sc)) {
    out.unresolved = true;
    return out;
  }
  if (sa == 0) aa = DD();
  if (sb == 0) bb = DD();
  if (sc == 0) cc = DD();
  DD candidates[2];
  int count;
  if (sa == 0) {
    if (sb == 0) {
      if (sc != 0) return out;
      // A zero eliminant can describe a continuum or an extraneous projection.
      int classification = free_axis(cell, qx, qy);
      out.unresolved = classification == 0;
      out.continuum = classification == 2;
      return out;
    }
    count = 1;
    candidates[0] = div(neg(cc), bb);
  } else {
    DD b2 = mul(bb, bb), ac4 = mul(DD(4.0), mul(aa, cc));
    DD discriminant = sub(b2, ac4);
    double error = arithmetic_guard * (mag(b2) + mag(ac4));
    if (!finite(discriminant)) { out.unresolved = true; return out; }
    if (discriminant.hi < -error) return out;
    if (discriminant.hi <= error ||
        (discriminant.hi != 0.0 && fabs(discriminant.hi) < DBL_MIN)) {
      out.unresolved = true;
      return out;
    }
    double s = sqrt(discriminant.hi);
    DD square_root = add(DD(s), div(sub(discriminant, mul(DD(s), DD(s))), DD(2.0 * s)));
    DD q = mul(DD(-0.5), add(bb, sign(bb) < 0 ? neg(square_root) : square_root));
    count = 2;
    candidates[0] = div(q, aa);
    candidates[1] = div(cc, q);
  }
  for (int j = 0; j < count; ++j) {
    Root r;
    r.cell = index;
    r.uv[0] = candidates[j];
    double au = mag(r.uv[0]);
    DD derivative = add(mul(DD(2.0), mul(aa, r.uv[0])), bb);
    double initial_error = arithmetic_guard * ((ap * au + bp) * au + cp) /
                           fabs(derivative.hi);
    if (finite(r.uv[0]) && isfinite(initial_error) &&
        (sub(r.uv[0], DD(cell.parameter_lo[0])).hi < -initial_error ||
         sub(r.uv[0], DD(cell.parameter_hi[0])).hi > initial_error)) continue;
    DD denx = add(m.c[0], mul(m.d[0], r.uv[0]));
    DD deny = add(m.c[1], mul(m.d[1], r.uv[0]));
    int k = mag(denx) >= mag(deny) ? 0 : 1;
    DD den = k == 0 ? denx : deny;
    DD num = neg(add(m.e[k], mul(m.b[k], r.uv[0])));
    if (sign(den) == 0) {
      out.unresolved = true;
      continue;
    }
    r.uv[1] = div(num, den);
    if (!refine(m, r)) { out.unresolved = true; continue; }
    if (!snap_boundary(cell, qx, qy, r)) { out.unresolved = true; continue; }
    int admitted = membership(cell, m, qx, qy, r);
    if (admitted == 0) { out.unresolved = true; continue; }
    if (admitted < 0) continue;
    out.root[out.count++] = r;
  }
  return out;
}

__device__ double cross_fast(double ax, double ay, double bx, double by) {
  return ax * by - ay * bx;
}

__device__ bool solve_fast(const cugeo_local_inverse_cell& cell, size_t index,
                           double qx, double qy, CellRoots& out) {
  constexpr double guard = 128.0 * DBL_EPSILON;
  Model m;
  if (!model(cell, qx, qy, m)) return false;
  double ex = m.e[0].hi, ey = m.e[1].hi;
  double bx = m.b[0].hi, by = m.b[1].hi;
  double cx = m.c[0].hi, cy = m.c[1].hi;
  double dx = m.d[0].hi, dy = m.d[1].hi;
  double a = cross_fast(bx, by, dx, dy);
  double b = cross_fast(ex, ey, dx, dy) + cross_fast(bx, by, cx, cy);
  double c = cross_fast(ex, ey, cx, cy);
  double ap = fabs(bx * dy) + fabs(by * dx);
  double bp = fabs(ex * dy) + fabs(ey * dx) + fabs(bx * cy) + fabs(by * cx);
  double cp = fabs(ex * cy) + fabs(ey * cx);
  if (fabs(a) <= guard * ap || fabs(b) <= guard * bp) return false;
  double disc = b * b - 4.0 * a * c;
  double disc_error = guard * (b * b + fabs(4.0 * a * c));
  if (!isfinite(disc)) return false;
  out.count = 0;
  out.unresolved = false;
  out.continuum = false;
  if (disc < -disc_error) return true;
  if (disc <= disc_error) return false;
  double q = -0.5 * (b + copysign(sqrt(disc), b));
  double candidates[2] = {q / a, c / q};
  for (int j = 0; j < 2; ++j) {
    double u = candidates[j];
    double au = fabs(u);
    double error_u = guard * ((ap * au + bp) * au + cp) / fabs(2.0 * a * u + b);
    if (!isfinite(u) || !isfinite(error_u)) return false;
    if (u < cell.parameter_lo[0] - error_u || u > cell.parameter_hi[0] + error_u) continue;
    double denx = cx + dx * u, deny = cy + dy * u;
    bool use_x = fabs(denx) >= fabs(deny);
    double den = use_x ? denx : deny;
    if (fabs(den) <= guard * (use_x ? fabs(cx) + fabs(dx * u) : fabs(cy) + fabs(dy * u)))
      return false;
    double v = -(use_x ? ex + bx * u : ey + by * u) / den;
    if (!isfinite(v)) return false;
    double j00 = bx + dx * v, j10 = by + dy * v;
    double j01 = cx + dx * u, j11 = cy + dy * u;
    double det = cross_fast(j00, j10, j01, j11);
    double permanent = fabs(j00 * j11) + fabs(j10 * j01);
    if (fabs(det) <= guard * permanent) return false;
    double fx = (ex + bx * u) + (cx + dx * u) * v;
    double fy = (ey + by * u) + (cy + dy * u) * v;
    u -= cross_fast(fx, fy, j01, j11) / det;
    v -= cross_fast(j00, j10, fx, fy) / det;
    if (!isfinite(u) || !isfinite(v)) return false;
    au = fabs(u);
    double av = fabs(v);
    double sx = fabs(ex) + fabs(bx) * au + (fabs(cx) + fabs(dx) * au) * av;
    double sy = fabs(ey) + fabs(by) * au + (fabs(cy) + fabs(dy) * au) * av;
    double rx = (ex + bx * u) + (cx + dx * u) * v;
    double ry = (ey + by * u) + (cy + dy * u) * v;
    if (fabs(rx) > guard * sx || fabs(ry) > guard * sy) return false;
    error_u = guard * (sx * fabs(j11) + sy * fabs(j01)) / fabs(det);
    double error_v = guard * (sx * fabs(j10) + sy * fabs(j00)) / fabs(det);
    double parameters[2] = {u, v}, errors[2] = {error_u, error_v};
    bool excluded = false;
    for (int k = 0; k < 2; ++k) {
      if (!isfinite(errors[k])) return false;
      if (parameters[k] < cell.parameter_lo[k] - errors[k] ||
          parameters[k] > cell.parameter_hi[k] + errors[k]) excluded = true;
    }
    if (excluded) continue;
    Root root;
    root.cell = index;
    for (int k = 0; k < 2; ++k) {
      double p = parameters[k], e = errors[k];
      // Interior roots require no shared-boundary identity predicate.
      if (p <= cell.parameter_lo[k] + e || p >= cell.parameter_hi[k] - e ||
          fabs(p) <= e || fabs(p - 1.0) <= e) return false;
      DD parameter = add(add(integer(cell.index[k]), DD(cell.center ? 0.5 : 0.0)), DD(p));
      DD source = add(DD(cell.source_offset[k]), mul(DD(cell.source_step[k]), parameter));
      double source_error = e * fabs(cell.source_step[k]) +
          arithmetic_guard * (fabs(cell.source_offset[k]) + fabs(cell.source_step[k]) * mag(parameter));
      if (!finite(source) || !isfinite(source_error) || source_error > 1e-9 ||
          !isfinite(cell.source_step[k]) || cell.source_step[k] == 0.0) return false;
      DD high = sub(source, integer(cell.source_extent[k]));
      if (source.hi < -source_error || high.hi > source_error) excluded = true;
      if (fabs(source.hi) <= source_error || fabs(high.hi) <= source_error) return false;
      double edge = nearbyint(source.hi * 2.0) * 0.5;
      if (mag(sub(source, DD(edge))) <= source_error) return false;
      root.uv[k] = DD(p);
      root.source[k] = source;
      root.boundary[k] = 0;
      root.error[k] = e;
    }
    if (!excluded) out.root[out.count++] = root;
  }
  return true;
}

__device__ double materialize(DD source) {
  double result = source.hi + source.lo;
  // A rounded integer/half-integer must retain the exact footprint's side.
  double edge = nearbyint(result * 2.0) * 0.5;
  if (result == edge) {
    int side = sign(sub(source, DD(edge)));
    if (side != 0) {
      if (result == 0.0) result = side * __longlong_as_double(1);
      else {
        uint64_t bits = uint64_t(__double_as_longlong(result));
        bits = (result > 0.0) == (side > 0) ? bits + 1 : bits - 1;
        result = __longlong_as_double(static_cast<long long>(bits));
      }
    }
  }
  return result;
}

template <bool Indexed>
__global__ __launch_bounds__(128, 8) void inverse_kernel(const cugeo_local_inverse_cell* cells,
                                CandidateIndex index,
                                size_t cell_count, double* x, double* y,
                                uint8_t* status, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(blockDim.x) * gridDim.x) {
    double qx = x[i], qy = y[i];
    uint8_t code = CUGEO_LOCAL_INVERSE_OUTSIDE;
    Root first;
    bool found = false, unresolved = false;
    if (status[i] != 0 || !isfinite(qx) || !isfinite(qy)) {
      code = CUGEO_LOCAL_INVERSE_COORDINATE_FAILURE;
    } else {
      Candidates candidates(index, qx, qy);
      for (size_t j = Indexed ? candidates.next() : 0; j < cell_count;
           j = Indexed ? candidates.next() : j + 1) {
        const auto& cell = cells[j];
        if (cell.kind == CUGEO_LOCAL_CELL_EMPTY || cell.kind == CUGEO_LOCAL_CELL_HOLE) continue;
        if (cell.kind != CUGEO_LOCAL_CELL_FINITE) { unresolved = true; continue; }
        if (qx < cell.world_lo[0] || qx > cell.world_hi[0] ||
            qy < cell.world_lo[1] || qy > cell.world_hi[1]) continue;
        CellRoots roots;
        if (!solve_fast(cell, j, qx, qy, roots)) roots = solve(cell, j, qx, qy);
        if (roots.continuum) { code = CUGEO_LOCAL_INVERSE_AMBIGUOUS; break; }
        unresolved = unresolved || roots.unresolved;
        for (int k = 0; k < roots.count; ++k) {
          if (!found) { first = roots.root[k]; found = true; }
          else if (!same_root(cells, first, roots.root[k])) {
            code = CUGEO_LOCAL_INVERSE_AMBIGUOUS;
            break;
          }
        }
        if (code == CUGEO_LOCAL_INVERSE_AMBIGUOUS) break;
      }
      if (code != CUGEO_LOCAL_INVERSE_AMBIGUOUS) {
        code = unresolved ? CUGEO_LOCAL_INVERSE_UNRESOLVED :
               found ? CUGEO_LOCAL_INVERSE_UNIQUE : CUGEO_LOCAL_INVERSE_OUTSIDE;
      }
    }
    x[i] = code == CUGEO_LOCAL_INVERSE_UNIQUE ? materialize(first.source[0]) : nan("");
    y[i] = code == CUGEO_LOCAL_INVERSE_UNIQUE ? materialize(first.source[1]) : nan("");
    status[i] = code;
  }
}

}

namespace {

bool current(const cugeo_local_inverse_grid& grid) {
  CUcontext context = nullptr;
  return cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == grid.context;
}

cudaError_t upload(cugeo_local_inverse_grid& grid,
                   const cugeo_local_inverse_cell* cells, size_t count,
                   uint32_t strategy) {
  std::vector<CandidateNode> nodes;
  std::vector<size_t> fallback;
  bool indexed = strategy == CUGEO_LOCAL_INVERSE_AUTO;
  if (indexed) {
    try {
      std::vector<size_t> ids;
      for (size_t i = 0; i < count; ++i) {
        if (cells[i].kind == CUGEO_LOCAL_CELL_EMPTY || cells[i].kind == CUGEO_LOCAL_CELL_HOLE)
          continue;
        if (bounded(cells[i])) ids.push_back(i);
        else fallback.push_back(i);
      }
      if (!ids.empty()) {
        if (ids.size() > (SIZE_MAX / sizeof(CandidateNode)) / 2) indexed = false;
        else {
          nodes.reserve(2 * ids.size() - 1);
          build_nodes(cells, ids, 0, ids.size(), nodes);
        }
      }
    } catch (const std::bad_alloc&) {
      indexed = false;
    } catch (const std::length_error&) {
      indexed = false;
    }
  }
  size_t cell_bytes = count * sizeof(*cells);
  if (cell_bytes != 0) {
    cudaError_t code = cudaMalloc(&grid.cells, cell_bytes);
    if (code != cudaSuccess) { cudaGetLastError(); return code; }
  }
  grid.cell_count = count;
  grid.device_bytes = cell_bytes;
  size_t node_bytes = indexed ? nodes.size() * sizeof(CandidateNode) : 0;
  size_t fallback_bytes = indexed ? fallback.size() * sizeof(size_t) : 0;
  if (fallback_bytes > SIZE_MAX - node_bytes ||
      node_bytes + fallback_bytes > SIZE_MAX - cell_bytes) indexed = false;
  size_t index_bytes = indexed ? node_bytes + fallback_bytes : 0;
  if (index_bytes != 0) {
    cudaError_t code = cudaMalloc(&grid.index_storage, index_bytes);
    if (code != cudaSuccess) cudaGetLastError();
    if (code == cudaErrorMemoryAllocation) {
      indexed = false;
    } else if (code != cudaSuccess) return code;
  }
  cudaError_t code = cudaSuccess;
  if (cell_bytes != 0)
    code = cudaMemcpyAsync(grid.cells, cells, cell_bytes, cudaMemcpyHostToDevice, grid.stream);
  if (indexed) {
    grid.index = {static_cast<CandidateNode*>(grid.index_storage),
                  grid.index_storage == nullptr ? nullptr : reinterpret_cast<size_t*>(
                      static_cast<char*>(grid.index_storage) + node_bytes),
                  nodes.size(), fallback.size()};
    grid.device_bytes += index_bytes;
    if (code == cudaSuccess && node_bytes != 0)
      code = cudaMemcpyAsync(const_cast<CandidateNode*>(grid.index.nodes), nodes.data(),
                             node_bytes, cudaMemcpyHostToDevice, grid.stream);
    if (code == cudaSuccess && fallback_bytes != 0)
      code = cudaMemcpyAsync(const_cast<size_t*>(grid.index.fallback), fallback.data(),
                             fallback_bytes, cudaMemcpyHostToDevice, grid.stream);
  }
  grid.indexed = indexed;
  // Temporary host nodes and the borrowed cell snapshot must survive every upload.
  cudaError_t completion = cudaStreamSynchronize(grid.stream);
  if (completion != cudaSuccess) std::abort();
  return code;
}

}

extern "C" int cugeo_local_ortho_inverse_prepare(const cugeo_local_inverse_cell* cells,
                                                 size_t cell_count, uint32_t strategy,
                                                 void* stream, cugeo_local_inverse_grid** out) {
  if (out == nullptr) return int(cudaErrorInvalidValue);
  *out = nullptr;
  if ((cell_count != 0 && cells == nullptr) || stream == nullptr ||
      strategy > CUGEO_LOCAL_INVERSE_SCAN ||
      cell_count > SIZE_MAX / sizeof(*cells)) return int(cudaErrorInvalidValue);
  auto* grid = new (std::nothrow) cugeo_local_inverse_grid;
  if (grid == nullptr) return int(cudaErrorMemoryAllocation);
  grid->stream = static_cast<cudaStream_t>(stream);
  CUcontext stream_context = nullptr;
  if (cuCtxGetCurrent(&grid->context) != CUDA_SUCCESS || grid->context == nullptr ||
      cuStreamGetCtx(static_cast<CUstream>(stream), &stream_context) != CUDA_SUCCESS ||
      stream_context != grid->context) {
    delete grid;
    return int(cudaErrorInvalidResourceHandle);
  }
  cudaError_t code = upload(*grid, cells, cell_count, strategy);
  if (code != cudaSuccess) {
    if (grid->index_storage != nullptr && cudaFree(grid->index_storage) != cudaSuccess)
      std::abort();
    if (grid->cells != nullptr && cudaFree(grid->cells) != cudaSuccess) std::abort();
    delete grid;
    return int(code);
  }
  *out = grid;
  return int(cudaSuccess);
}

extern "C" int cugeo_local_ortho_inverse_release(cugeo_local_inverse_grid** slot) {
  if (slot == nullptr) return int(cudaErrorInvalidValue);
  auto* grid = *slot;
  if (grid == nullptr) return int(cudaSuccess);
  if (!current(*grid)) return int(cudaErrorInvalidResourceHandle);
  cudaError_t code = cudaStreamSynchronize(grid->stream);
  if (code != cudaSuccess) return int(code);
  if (grid->index_storage != nullptr) {
    code = cudaFree(grid->index_storage);
    if (code != cudaSuccess) return int(code);
    grid->index_storage = nullptr;
  }
  if (grid->cells != nullptr) {
    code = cudaFree(grid->cells);
    if (code != cudaSuccess) return int(code);
    grid->cells = nullptr;
  }
  delete grid;
  *slot = nullptr;
  return int(cudaSuccess);
}

extern "C" int cugeo_local_ortho_inverse_info(const cugeo_local_inverse_grid* grid,
                                              size_t* device_bytes, uint32_t* indexed,
                                              size_t* temporary_device_bytes,
                                              size_t* stream_synchronizations) {
  if (grid == nullptr || device_bytes == nullptr || indexed == nullptr ||
      temporary_device_bytes == nullptr || stream_synchronizations == nullptr)
    return int(cudaErrorInvalidValue);
  *device_bytes = grid->device_bytes;
  *indexed = uint32_t(grid->indexed);
  *temporary_device_bytes = grid->temporary_device_bytes;
  *stream_synchronizations = grid->stream_synchronizations;
  return int(cudaSuccess);
}

extern "C" int cugeo_local_ortho_inverse(const cugeo_local_inverse_grid* grid,
                                         double* x, double* y,
                                         uint8_t* status, size_t query_count,
                                         void* stream) {
  if (query_count == 0) return int(cudaSuccess);
  if (grid == nullptr || x == nullptr || y == nullptr ||
      x == y || status == nullptr || stream == nullptr ||
      query_count > SIZE_MAX / sizeof(double)) return int(cudaErrorInvalidValue);
  if (stream != grid->stream || !current(*grid)) return int(cudaErrorInvalidResourceHandle);
  size_t blocks = query_count / 128 + size_t(query_count % 128 != 0);
  unsigned blocks_x = unsigned(blocks > 65535 ? 65535 : blocks);
  if (grid->indexed)
    inverse_kernel<true><<<blocks_x, 128, 0, grid->stream>>>(
        grid->cells, grid->index, grid->cell_count, x, y, status, query_count);
  else
    inverse_kernel<false><<<blocks_x, 128, 0, grid->stream>>>(
        grid->cells, grid->index, grid->cell_count, x, y, status, query_count);
  return int(cudaGetLastError());
}

#include "device_grid.cuh"
