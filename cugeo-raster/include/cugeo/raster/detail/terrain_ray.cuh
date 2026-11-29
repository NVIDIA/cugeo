// SPDX-FileCopyrightText: Copyright 2013-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapted Rugged terrain intersection; attribution is in THIRD_PARTY_NOTICES.md.
#pragma once
#include <cuda_runtime.h>
#include <cugeo/proj/experimental/device/route.cuh>
#include <cmath>

namespace cugeo_terrain {
constexpr size_t DEVICE_INTERFACE = 1;
struct V {
  double x, y, z;
};
__device__ V add(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ V sub(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ V mul(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ double norm(V a) { return sqrt(dot(a, a)); }
constexpr double A = 6378137., F = 1. / 298.257223563, B = A * (1 - F),
                 E2 = F * (2 - F), RAD = 0.017453292519943295;
__device__ cugeo_proj_device_route_cartesian_v1 ellipsoid() {
  return {A, E2, 1 / A, 1 - F, E2 / (1 - E2)};
}
__device__ V xyz(V g) {
  const auto point = cugeo::proj::experimental::device_v1::cartesian(
      ellipsoid(), {g.x, g.y, g.z});
  return {point.x, point.y, point.z};
}
__device__ V geo(V v) {
  const auto point = cugeo::proj::experimental::device_v1::geodetic(
      ellipsoid(), {v.x, v.y, v.z});
  return {point.x, point.y, point.z};
}
__device__ V up(V g) {
  return {cos(g.y) * cos(g.x), cos(g.y) * sin(g.x), sin(g.y)};
}
__device__ V atHeight(V p, V l, double h) {
  double k0 = -dot(p, l), r = A + h,
         k = k0 - sqrt(r * r - dot(add(p, mul(l, k0)), add(p, mul(l, k0))));
  for (int i = 0; i < 10; i++) {
    V v = add(p, mul(l, k)), g = geo(v);
    double dh = h - g.z;
    if (fabs(dh) <= 1e-7)
      return v;
    k += dh / dot(up(g), l);
  }
  return add(p, mul(l, k));
}
__device__ V atLon(V p, V l, double lon, V ref) {
  V n = {-sin(lon), cos(lon), 0};
  double d = dot(l, n);
  return fabs(d) < 1e-12 ? ref : add(p, mul(l, -dot(p, n) / d));
}
__device__ V atLat(V p, V l, double lat, V ref) {
  double s = sin(lat), ss = s * s, cc = 1 - ss,
         apex = -A * E2 * s / sqrt(1 - E2 * ss), k0 = dot(sub(ref, p), l);
  V d = add(p, mul(l, k0));
  d.z -= apex;
  double a = ss * (l.x * l.x + l.y * l.y) - cc * l.z * l.z,
         b = ss * (d.x * l.x + d.y * l.y) - cc * d.z * l.z,
         c = ss * (d.x * d.x + d.y * d.y) - cc * d.z * d.z;
  if (b * b < a * c)
    return ref;
  double root = sqrt(b * b - a * c),
         k1 = b > 0 ? -(root + b) / a : c / (root - b), k2 = c / (a * k1);
  bool ok1 = (d.z + k1 * l.z) * lat >= 0, ok2 = (d.z + k2 * l.z) * lat >= 0;
  if (!ok1 && !ok2)
    return ref;
  double k = ok1 ? (ok2 ? (fabs(k1) <= fabs(k2) ? k1 : k2) : k1) : k2;
  return add(p, mul(l, k0 + k));
}
struct Tile {
  const double *h;
  const double *tree;
  const double *meta;
  int n, m, levels;
  double lat, lon, dy, dx, hmin, hmax;
};
struct TerrainTilePointers { const double *heights, *tree; };

__device__ Tile tileAt(const double *h, const double *tree, const double *meta,
                       int id) {
  const double *t = meta + id * 64;
  const auto *pointers = reinterpret_cast<const TerrainTilePointers *>(h);
  return {tree ? h + (long long)t[8] : pointers[id].heights,
          tree ? tree + (long long)t[9] : pointers[id].tree,
          t,
          (int)t[0],
          (int)t[1],
          (int)t[10],
          t[2],
          t[3],
          t[4],
          t[5],
          t[6],
          t[7]};
}
__device__ int ri(Tile t, V g) { return (int)floor((g.y - t.lat) / t.dy); }
__device__ int ci(Tile t, V g) { return (int)floor((g.x - t.lon) / t.dx); }
__device__ bool inside(Tile t, V g) {
  int r = ri(t, g), c = ci(t, g);
  return r >= 0 && r < t.n - 1 && c >= 0 && c < t.m - 1;
}
__device__ int clampi(int x, int n) { return max(0, min(x, n)); }
constexpr int CACHE_SIZE = 12;
constexpr int MAX_REQUESTS = 32;
__device__ int choose(const double *h, const double *tree, const double *meta,
                      int nt, V g, int *cache, double *trace, int *requests) {
  int id = -1, found = CACHE_SIZE - 1;
  for (int i = 0; i < CACHE_SIZE; i++) {
    if (cache[i] >= 0 && inside(tileAt(h, tree, meta, cache[i]), g)) {
      id = cache[i];
      found = i;
      break;
    }
  }
  if (id < 0) {
    int x = (int)floor(g.x / RAD), y = (int)floor(g.y / RAD);
    for (int i = 0; i < nt; i++) {
      const double *t = meta + i * 64;
      if (x == (int)t[11] && y == (int)t[12]) {
        id = i;
        break;
      }
    }
  }
  if (id >= 0) {
    for (int i = found; i > 0; i--)
      cache[i] = cache[i - 1];
    cache[0] = id;
  }
  if (trace) {
    if (*requests < MAX_REQUESTS) {
      trace[*requests * 3] = g.x;
      trace[*requests * 3 + 1] = g.y;
      trace[*requests * 3 + 2] = id;
    }
    ++*requests;
  }
  return id;
}
__device__ V topo(V g, V l) {
  V v = xyz(g);
  double r = hypot(v.x, v.y), b2r = B * B * r, a2z = A * A * v.z,
         q = a2z * a2z + b2r * b2r,
         rho = q * sqrt(q) / (B * B * a2z * a2z + A * A * b2r * b2r);
  V east = {-sin(g.x), cos(g.x), 0},
    north = {-sin(g.y) * cos(g.x), -sin(g.y) * sin(g.x), cos(g.y)};
  return {dot(l, east) / r, dot(l, north) / rho, dot(l, up(g))};
}
__device__ V invalid() { return {NAN, NAN, NAN}; }
__device__ V cell(Tile t, V p, V v, int row, int col) {
  // The local tangent intersection admits Rugged's one-eighth-cell margin.
  row = clampi(row, t.n - 2);
  col = clampi(col, t.m - 2);
  long long idx = (long long)row * t.m + col;
  double z00 = t.h[idx], z01 = t.h[idx + t.m], z10 = t.h[idx + 1],
         z11 = t.h[idx + t.m + 1];
  double ax = (p.x - (t.lon + col * t.dx)) / t.dx,
         ay = (p.y - (t.lat + row * t.dy)) / t.dy, bx = ax + v.x / t.dx,
         by = ay + v.y / t.dy;
  double a = (ax - bx) * (ay - by) * (z00 - z10 - z01 + z11);
  double b = ((ax - bx) * (1 - ay) + (ay - by) * (1 - ax)) * z00 +
             (ax * (ay - by) - (ax - bx) * (1 - ay)) * z10 +
             (ay * (ax - bx) - (ay - by) * (1 - ax)) * z01 +
             ((bx - ax) * ay + (by - ay) * ax) * z11 + p.z - (p.z + v.z);
  double c = (1 - ax) * ((1 - ay) * z00 + ay * z01) +
             ax * ((1 - ay) * z10 + ay * z11) - p.z;
  double t1, t2;
  if (fabs(a) <= 0x1p-53 * fabs(c)) {
    t1 = -c / b;
    if (isnan(t1))
      t1 = 0;
    t2 = INFINITY;
  } else {
    if (b * b < 4 * a * c)
      return invalid();
    double s = sqrt(b * b - 4 * a * c);
    t1 = b < 0 ? (s - b) / (2 * a) : -2 * c / (b + s);
    t2 = c / (a * t1);
  }
  double xx = ax + t1 * v.x / t.dx, yy = ay + t1 * v.y / t.dy;
  if (!(xx >= -.125 && xx <= 1.125 && yy >= -.125 && yy <= 1.125))
    t1 = INFINITY;
  xx = ax + t2 * v.x / t.dx;
  yy = ay + t2 * v.y / t.dy;
  if (!(xx >= -.125 && xx <= 1.125 && yy >= -.125 && yy <= 1.125))
    t2 = INFINITY;
  double s = fmin(t1, t2);
  return isfinite(s) ? add(p, mul(v, s)) : invalid();
}
__device__ double elevation(Tile t, V g) {
  int r = clampi(ri(t, g), t.n - 2), c = clampi(ci(t, g), t.m - 2);
  double a = (g.x - t.lon) / t.dx - c, b = (g.y - t.lat) / t.dy - r;
  long long i = (long long)r * t.m + c;
  return (1 - b) * ((1 - a) * t.h[i] + a * t.h[i + 1]) +
         b * ((1 - a) * t.h[i + t.m] + a * t.h[i + t.m + 1]);
}
__device__ V project(V g, V p, V l) {
  return geo(add(p, mul(l, dot(sub(xyz(g), p), l))));
}
struct Frame {
  V a, b;
  int ar, ac, br, bc, depth;
};
__device__ long long size(Frame f) {
  return ((long long)abs(f.ar - f.br) + 1) * (abs(f.ac - f.bc) + 1);
}
__device__ bool inrange(int x, int a, int b) {
  return x >= min(a, b) && x <= max(a, b);
}
__device__ V leaf(Tile t, V p, V l, Frame f, int *status) {
  V best = invalid(), v = topo(f.a, l);
  double dist = INFINITY;
  for (int i = min(f.ar, f.br); i <= max(f.ar, f.br); i++)
    for (int j = min(f.ac, f.bc); j <= max(f.ac, f.bc); j++) {
      int r = clampi(i, t.n - 2), c = clampi(j, t.m - 2);
      long long at = (long long)r * t.m + c;
      if (!isfinite(t.h[at]) || !isfinite(t.h[at + 1]) ||
          !isfinite(t.h[at + t.m]) || !isfinite(t.h[at + t.m + 1])) {
        continue;
      }
      V g = cell(t, f.a, v, i, j);
      if (!isfinite(g.z))
        continue;
      double s = dot(sub(xyz(g), p), l);
      if (s <= 0)
        continue;
      V pr = geo(add(p, mul(l, s)));
      g = cell(t, pr, topo(pr, l), i, j);
      if (!isfinite(g.z))
        continue;
      s = dot(sub(xyz(g), p), l);
      if (s < dist) {
        dist = s;
        best = g;
      }
    }
  return best;
}
__device__ V traverse(Tile t, V p, V l, V a, V b, int *status) {
  // Reverse-push children to retain Rugged's depth-first, near-to-far order.
  Frame stack[64];
  int count = 1;
  stack[0] = {a,
              b,
              clampi(ri(t, a), t.n - 1),
              clampi(ci(t, a), t.m - 1),
              clampi(ri(t, b), t.n - 1),
              clampi(ci(t, b), t.m - 1),
              0};
  while (count > 0) {
    Frame f = stack[--count];
    if (size(f) < 4 || f.depth > 30) {
      V g = leaf(t, p, l, f, status);
      if (*status) return invalid();
      if (isfinite(g.z))
        return g;
      continue;
    }
    int level = -1;
    for (int z = 0; z < t.levels; z++) {
      int k = t.levels - z;
      if ((f.ar >> (k / 2)) != (f.br >> (k / 2)) ||
          (f.ac >> ((k + 1) / 2)) != (f.bc >> ((k + 1) / 2)))
        break;
      level = z;
    }
    if (level >= 0) {
      int k = t.levels - level, rr = f.br >> (k / 2),
          cc = f.bc >> ((k + 1) / 2), cols = 1 + ((t.m - 1) >> ((k + 1) / 2));
      if (f.b.z >=
          t.tree[(long long)t.meta[13 + level] + (long long)rr * cols + cc])
        continue;
    }
    bool column = ((level + 1) & 1) == (t.levels & 1);
    int start = column ? f.ac : f.ar, stop = column ? f.bc : f.br;
    int step = 1 << ((t.levels + (column ? 1 : 0) - (level + 1)) / 2),
        lo = min(start, stop), hi = max(start, stop) + 1,
        begin = ((lo + step - 1) / step) * step,
        n = max(0, (hi - begin + step - 1) / step);
    Frame children[4];
    int nc = 0;
    V previous = f.a;
    int pr = f.ar, pc = f.ac;
    for (int z = 0; z < n; z++) {
      int cross = begin + (start <= stop ? z : n - 1 - z) * step;
      double value = column ? t.lon + cross * t.dx : t.lat + cross * t.dy,
             ent = column ? f.a.x : f.a.y, ext = column ? f.b.x : f.b.y;
      if (value < fmin(ent, ext) - .01 / A || value > fmax(ent, ext) + .01 / A)
        continue;
      V v =
          column ? atLon(p, l, value, xyz(f.a)) : atLat(p, l, value, xyz(f.a));
      V gp = geo(v);
      int other = clampi(column ? ri(t, gp) : ci(t, gp),
                         column ? t.n - 1 : t.m - 1),
          before = cross - (start <= stop ? 1 : 0),
          after = cross - (start <= stop ? 0 : 1);
      if (inrange(before, start, stop)) {
        Frame child = {previous,
                       gp,
                       pr,
                       pc,
                       column ? other : before,
                       column ? before : other,
                       f.depth + 1};
        if (size(child) >= size(f))
          child.depth = 31;
        if (nc >= 4) {
          *status = 2;
          return invalid();
        }
        children[nc++] = child;
      }
      previous = gp;
      pr = column ? other : after;
      pc = column ? after : other;
    }
    if (inrange(pr, f.ar, f.br) && inrange(pc, f.ac, f.bc)) {
      Frame child = {previous, f.b, pr, pc, f.br, f.bc, f.depth + 1};
      if (size(child) >= size(f))
        child.depth = 31;
      if (nc >= 4) {
        *status = 2;
        return invalid();
      }
      children[nc++] = child;
    }
    if (count + nc > 64) {
      *status = 2;
      return invalid();
    }
    for (int z = nc - 1; z >= 0; z--)
      stack[count++] = children[z];
  }
  return invalid();
}

__device__ V intersection(const double *, const double *, const double *, int,
                          V, V, int *, int *, int *, double *, int *);

__device__ void locate(
    const double *heights, const double *tree, const double *metadata, int tiles,
    const double *ray, double *output, unsigned char *failure) {
  V p = {ray[0], ray[1], ray[2]}, l = {ray[3], ray[4], ray[5]};
  if (!isfinite(norm(p)) || !isfinite(norm(l)) || norm(l) == 0) {
    *failure = 5;
    return;
  }
  l = mul(l, 1 / norm(l));
  int cache[CACHE_SIZE];
  for (int &entry : cache) entry = -1;
  int status = 0, id = -1, requests = 0;
  V g = intersection(heights, tree, metadata, tiles, p, l, &id, &status,
                     cache, nullptr, &requests);
  bool converged = false;
  for (int i = 0; i < 100 && isfinite(g.z); ++i) {
    V pr = project(g, p, l);
    id = choose(heights, tree, metadata, tiles, pr, cache, nullptr, &requests);
    if (id < 0) { status = 1; break; }
    Tile t = tileAt(heights, tree, metadata, id);
    V found = cell(t, pr, topo(pr, l), ri(t, pr), ci(t, pr));
    if (isfinite(found.z)) { g = found; converged = true; break; }
    V ref = xyz(pr), v = topo(pr, l);
    int row = ri(t, pr), col = ci(t, pr);
    V x = atLon(ref, l, t.lon + (v.x <= 0 ? col : col + 1) * t.dx, ref);
    V y = atLat(ref, l, t.lat + (v.y <= 0 ? row : row + 1) * t.dy, ref);
    V next = dot(sub(x, ref), sub(x, ref)) <= dot(sub(y, ref), sub(y, ref)) ? x : y;
    next = add(next, mul(l, .01));
    g = geo(next);
    if (elevation(t, g) >= g.z) { converged = true; break; }
    g = intersection(heights, tree, metadata, tiles, next, l, &id, &status,
                     cache, nullptr, &requests);
  }
  if (!converged || status || !isfinite(g.x) || !isfinite(g.y) || !isfinite(g.z)) {
    *failure = 4;
    return;
  }
  output[0] = g.x / RAD;
  output[1] = g.y / RAD;
  output[2] = g.z;
  *failure = 0;
}
__device__ V intersection(const double *h, const double *tree,
                          const double *meta, int nt, V p, V l, int *id,
                          int *status, int *cache, double *trace,
                          int *requests) {
  V gp0 = geo(atHeight(p, l, 0));
  *id = choose(h, tree, meta, nt, gp0, cache, trace, requests);
  if (*id < 0) {
    *status = 1;
    return invalid();
  }
  Tile t = tileAt(h, tree, meta, *id);
  double hmax = t.hmax;
  V current;
  for (int i = 0; i < 100; i++) {
    current = geo(atHeight(p, l, hmax + .01));
    if (dot(sub(p, xyz(current)), l) > 0) {
      current = geo(p);
      double row = (current.y - t.lat) / t.dy,
             col = (current.x - t.lon) / t.dx;
      if (!(row >= -.125 && row < t.n - 1 + .125 &&
            col >= -.125 && col < t.m - 1 + .125) ||
          !(current.z >= elevation(t, current))) {
        *status = 4;
        return invalid();
      }
    }
    if (inside(t, current))
      break;
    *id = choose(h, tree, meta, nt, current, cache, trace, requests);
    if (*id < 0) {
      *status = 1;
      return invalid();
    }
    t = tileAt(h, tree, meta, *id);
    hmax = fmax(hmax, t.hmax);
    if (i == 99) {
      *status = 3;
      return invalid();
    }
  }
  for (int it = 0; it < 100; it++) {
    V exit = geo(atHeight(p, l, t.hmin - .01)), ep = xyz(exit);
    bool side = !inside(t, exit);
    if (side) {
      int r = ri(t, exit), c = ci(t, exit);
      V x = ep, y = ep;
      if (r < 0 || r > t.n - 2)
        y = atLat(p, l, t.lat + (r < 0 ? 0 : t.n - 1) * t.dy, ep);
      if (c < 0 || c > t.m - 2)
        x = atLon(p, l, t.lon + (c < 0 ? 0 : t.m - 1) * t.dx, ep);
      exit =
          geo(dot(sub(x, p), sub(x, p)) <= dot(sub(y, p), sub(y, p)) ? x : y);
    }
    V found = traverse(t, p, l, current, exit, status);
    if (isfinite(found.z))
      return found;
    if (*status)
      return invalid();
    if (!side) {
      Frame f = {current,
                 exit,
                 clampi(ri(t, current), t.n - 1),
                 clampi(ci(t, current), t.m - 1),
                 clampi(ri(t, exit), t.n - 1),
                 clampi(ci(t, exit), t.m - 1),
                 0};
      return leaf(t, p, l, f, status);
    }
    current = geo(add(xyz(exit), mul(l, .01)));
    *id = choose(h, tree, meta, nt, current, cache, trace, requests);
    if (*id < 0) {
      *status = 1;
      return invalid();
    }
    t = tileAt(h, tree, meta, *id);
    if (elevation(t, current) >= current.z)
      return current;
  }
  *status = 3;
  return invalid();
}
} // namespace cugeo_terrain
