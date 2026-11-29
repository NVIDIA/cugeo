// SPDX-FileCopyrightText: Copyright (c) 2008, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2015, Sean Gillies <sean@mapbox.com>
// SPDX-FileCopyrightText: Copyright (c) 2006, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2007-2013, Even Rouault <even.rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2021, CLS
// SPDX-FileCopyrightText: Copyright (c) 2022, Planet Labs
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT

#pragma once
#include "geolocation_inverse.cuh"
#include <algorithm>
#include <cfloat>
#include <climits>

namespace geolocation_planning {
using namespace geolocation_inverse;

struct Pair { double x, y; };

__device__ inline Pair node(const GeolocationGrid &g, size_t x, size_t y) {
  return {load(g.x, x, g.separable ? 0 : y),
          load(g.y, g.separable ? y : x, g.separable ? 0 : y)};
}

__device__ inline bool marked(const GeolocationGrid &g, Pair p) {
  return g.has_x_nodata && p.x == g.x_nodata;
}

__device__ inline double shift(double reference, double x, bool geographic) {
  if (geographic && reference < -170 && x > 170) return x - 360;
  if (geographic && reference > 170 && x < -170) return x + 360;
  return x;
}

__device__ inline double unshift(double x, bool geographic) {
  return geographic ? (x > 180 ? x - 360 : (x < -180 ? x + 360 : x)) : x;
}

__device__ inline bool finite(Pair p) { return isfinite(p.x) && isfinite(p.y); }
__device__ inline bool checked_result(Pair p,uint32_t *reason) {
  bool valid=finite(p);
  if (!valid && reason) *reason=geolocation_numeric::NonFinite;
  return valid;
}

__device__ __noinline__ bool forward_lattice(const GeolocationGrid &g,
                                            double u, double v, bool geographic,
                                            Pair &result,uint32_t *reason=nullptr) {
  if (!isfinite(u) || !isfinite(v)) return false;
  size_t i = size_t(fmin(fmax(0., u), double(g.node_width - 1)));
  size_t j = size_t(fmin(fmax(0., v), double(g.node_height - 1)));
  for (int attempt = 0; attempt < 2; ++attempt) {
    Pair p = node(g, i, j);
    if (marked(g, p)) return false;
    bool right = i + 1 < g.node_width, bottom = j + 1 < g.node_height;
    if (right && bottom) {
      Pair q = node(g, i + 1, j), r = node(g, i, j + 1), s = node(g, i + 1, j + 1);
      if (!marked(g, q) && !marked(g, r) && !marked(g, s)) {
        const double fu = u - double(i), fv = v - double(j);
        result = {unshift((1-fv) * (p.x + fu * (shift(p.x, q.x, geographic)-p.x)) +
                           fv * (shift(p.x, r.x, geographic) + fu *
                           (shift(p.x, s.x, geographic)-shift(p.x, r.x, geographic))), geographic),
                  (1-fv) * (p.y + fu * (q.y-p.y)) + fv * (r.y + fu * (s.y-r.y))};
        return checked_result(result,reason);
      }
    }
    if (!right && i && bottom) { --i; continue; }
    if (!bottom && j && right) { --j; continue; }
    if (!right && !bottom && i && j) { --i; --j; continue; }
    if (right && !marked(g, node(g, i + 1, j))) {
      Pair q = node(g, i + 1, j);
      result = {unshift(p.x + (u-double(i)) * (shift(p.x, q.x, geographic)-p.x), geographic),
                p.y + (u-double(i)) * (q.y-p.y)};
    } else if (bottom && !marked(g, node(g, i, j + 1))) {
      Pair q = node(g, i, j + 1);
      result = {unshift(p.x + (v-double(j)) * (shift(p.x, q.x, geographic)-p.x), geographic),
                p.y + (v-double(j)) * (q.y-p.y)};
    } else result = p;
    return checked_result(result,reason);
  }
  return false;
}

__device__ inline bool forward(const GeolocationGrid &g, Pair p, bool geographic,
                               Pair &result,uint32_t *reason=nullptr) {
  if (!finite(p)) return false;
  double u=(p.x-g.offsets[0])/g.steps[0]-(g.center?.5:0.);
  double v=(p.y-g.offsets[1])/g.steps[1]-(g.center?.5:0.);
  if (!isfinite(u) || !isfinite(v)) {
    if (reason) *reason=geolocation_numeric::NonFinite;
    return false;
  }
  return forward_lattice(g,u,v,geographic,result,reason);
}

__device__ inline bool virtual_node(const GeolocationGrid &g, int64_t x, int64_t y,
                                    bool geographic, Pair &p,uint32_t *reason) {
  if (x>=0 && y>=0 && uint64_t(x)<g.node_width && uint64_t(y)<g.node_height) {
    p=node(g,size_t(x),size_t(y));
    if (marked(g,p)) return false;
    return checked_result(p,reason);
  }
  return forward_lattice(g,double(x),double(y),geographic,p,reason);
}

struct Extrema {
  Pair points[4];
  uint64_t order[4];
};

__device__ inline Extrema empty_extrema() {
  Extrema e;
  for (int k = 0; k < 4; ++k) {
    e.points[k] = {(k == 1 ? -DBL_MAX : DBL_MAX), (k == 3 ? -DBL_MAX : DBL_MAX)};
    e.order[k] = UINT64_MAX;
  }
  return e;
}

__device__ inline void extend(Extrema &e, Pair p, uint64_t order) {
  double values[4] = {p.x, p.x, p.y, p.y};
  for (int k = 0; k < 4; ++k) {
    double previous = k < 2 ? e.points[k].x : e.points[k].y;
    bool earlier = values[k] == previous && order < e.order[k];
    if ((k % 2 ? values[k] > previous : values[k] < previous) || earlier) {
      e.points[k] = p; e.order[k] = order;
    }
  }
}

struct MergeExtrema {
  __device__ inline Extrema operator()(Extrema a, const Extrema &b) const {
    for (int k = 0; k < 4; ++k) {
      double av = k < 2 ? a.points[k].x : a.points[k].y;
      double bv = k < 2 ? b.points[k].x : b.points[k].y;
      if ((k % 2 ? bv > av : bv < av) || (av == bv && b.order[k] < a.order[k])) {
        a.points[k] = b.points[k]; a.order[k] = b.order[k];
      }
    }
    return a;
  }
};

__device__ inline uint64_t node_order(size_t x, size_t y, size_t width, size_t height) {
  const size_t block_height = min(size_t(1024), height-(y/1024)*1024);
  const size_t block_width = min(size_t(1024), width-(x/1024)*1024);
  return (y/1024)*1024*width + (x/1024)*1024*block_height + (y%1024)*block_width + x%1024;
}


struct Seed { float x, y; uint32_t reason; };
constexpr float missing_seed = -10.f;

__device__ inline Seed missing(uint32_t reason = geolocation_numeric::None) {
  return {missing_seed, missing_seed, reason};
}

// A quadrilateral's chart and first containing branch are planning policy.
// Its roots and coordinate certificates use the shared bounded classifier.
__device__ __noinline__ int quad_impl(Arena &arena, const GeolocationGrid &g, bool geographic,
    int64_t i, int64_t j, Pair query, Pair &result, bool coordinates,
    unsigned updates[4]) {
  Pair nodes[4];
  for (int n = 0; n < 4; ++n)
    if (!virtual_node(g, i + (n&1), j + (n>>1), geographic, nodes[n],&arena.reason))
      return arena.reason ? -1 : -2;
  bool seam = geographic;
  for (auto p : nodes) seam &= fabs(p.x) > 170;
  seam &= fabs(nodes[1].x-nodes[0].x)>180 || fabs(nodes[2].x-nodes[0].x)>180 ||
          fabs(nodes[3].x-nodes[0].x)>180;
  if (seam) for (auto &p : nodes) if (p.x > 0) p.x -= 360;
  for (int chart = 0; chart < (seam ? 2 : 1); ++chart) {
    RefinementScope work(arena, updates + 2 * chart);
    if (chart) for (auto &p : nodes) p.x += 360;
    bool inside = false, boundary = false;
    const int ring[5] = {0, 1, 3, 2, 0};
    for (int n = 0; n < 4; ++n) {
      Pair p = nodes[ring[n]], q = nodes[ring[n+1]];
      double cross_value;
      {
        auto ax = Expansion::scalar(arena, q.x).sub(Expansion::scalar(arena, p.x), 2);
        auto ay = Expansion::scalar(arena, q.y).sub(Expansion::scalar(arena, p.y), 2);
        auto bx = Expansion::scalar(arena, query.x).sub(Expansion::scalar(arena, p.x), 2);
        auto by = Expansion::scalar(arena, query.y).sub(Expansion::scalar(arena, p.y), 2);
        cross_value = cross(ax, ay, bx, by, 16).sign();
      }
      if (arena.reason || arena.exhausted) return -1;
      if ((p.x!=q.x || p.y!=q.y) && !cross_value && query.x >= fmin(p.x,q.x) && query.x <= fmax(p.x,q.x) &&
          query.y >= fmin(p.y,q.y) && query.y <= fmax(p.y,q.y)) boundary = true;
      if ((p.y > query.y) != (q.y > query.y))
        if ((cross_value > 0) == (q.y > p.y)) inside = !inside;
    }
    if (!inside && !boundary) continue;
    if (!coordinates) return 1;
    Witness w{};
    // Transposing the local parameters makes the reference's analytic V
    // branch the classifier's primary parameter; no floating root is a proof.
    for (int n = 0; n < 4; ++n) {
      auto p = nodes[(n>>1) + 2*(n&1)];
      w.nodes[n][0] = p.x; w.nodes[n][1] = p.y;
    }
    w.query[0] = query.x; w.query[1] = query.y;
    for (int k = 0; k < 2; ++k) {
      w.axes[k] = {0,1,0,2,false}; w.domain[k] = {0,1};
    }
    bool upper = false;
    {
      Row x(arena, w.nodes, w.query, 0, 16), y(arena, w.nodes, w.query, 1, 16);
      Polynomial polynomial(x,y);
      upper = polynomial.a.sign() < 0;
    }
    if (arena.reason || arena.exhausted) return -1;
    Witness roots[2];
    int count = solve_cell(arena, w, roots);
    if (count <= 0) {
      if (!arena.reason) arena.reason = geolocation_numeric::Unsupported;
      return -1;
    }
    w = roots[count == 2 && upper ? 1 : 0];
    const int64_t indices[2] = {j,i};
    for (int k = 0; k < 2; ++k) {
      int axis = 1-k;
      auto index = indices[k];
      w.axes[k] = {g.offsets[axis],g.steps[axis],uint64_t(index<0 ? -index : index),
                   axis ? g.source_height : g.source_width,g.center != 0,index<0};
    }
    double out[2]; Interval bounds[2];
    if (complete(arena, w, false, out, bounds, true)) return -1;
    result = {out[1],out[0]};
    return 1;
  }
  return 0;
}

__device__ __noinline__ int quad(Arena &arena, const GeolocationGrid &g, bool geographic,
    int64_t i, int64_t j, Pair query, Pair &result, bool coordinates) {
  unsigned updates[4]={};
  int code=quad_impl(arena,g,geographic,i,j,query,result,coordinates,updates);
  if (arena.reason==geolocation_numeric::Underflow && !arena.exhausted && !arena.dyadic) {
    arena.reason=geolocation_numeric::None;
    arena.dyadic=true;
    code=quad_impl(arena,g,geographic,i,j,query,result,coordinates,updates);
    arena.dyadic=false;
  }
  return code;
}

constexpr double lattice_step=1./1.3;
struct Range { double first, end; };
struct RangeCursor {
  size_t count, block=0;
  double value=-lattice_step;
  __host__ __device__ explicit RangeCursor(size_t n):count(n) {}
  __host__ __device__ Range next() {
    double first=value;
    for (;value<=double(count)+2*lattice_step;value+=lattice_step) {
      size_t current=size_t(fmax(0.,value/1024));
      if (current>block) { ++block; return {first,value+lattice_step/10}; }
    }
    // The reference assigns the terminal bound to the exit point's block.
    // A preceding block retains its zero-initialized bound.
    double end=size_t(fmax(0.,value/1024))==block ? value+lattice_step/10 : 0.;
    ++block;
    return {first,end};
  }
};
__device__ __noinline__ void update_seed(const GeolocationGrid &g,
    const GeolocationPlanningInfo &info, double u, double v, double weight,
    float &x, float &y, float &total) {
  float nx = x + float(weight*((u+(g.center?.5:0.))*g.steps[0]+g.offsets[0]));
  float ny = y + float(weight*((v+(g.center?.5:0.))*g.steps[1]+g.offsets[1]));
  float nt = total + float(weight);
  if (!(nt > 0)) return;
  double au = (nx/nt-g.offsets[0])/g.steps[0]-(g.center?.5:0.);
  double av = (ny/nt-g.offsets[1])/g.steps[1]-(g.center?.5:0.);
  size_t ai = size_t(fmin(fmax(0.,au),double(g.node_width-1)));
  size_t aj = size_t(fmin(fmax(0.,av),double(g.node_height-1)));
  Pair averaged = node(g,ai,aj);
  // Conversion truncates toward zero before the unsigned edge comparison.
  bool edge = u <= -1 || v <= -1 || u >= double(g.node_width-1) || v >= double(g.node_height-1);
  if (marked(g,averaged)) return;
  if (!edge) {
    Pair original = node(g,size_t(fmax(0.,u)),size_t(fmax(0.,v)));
    if (!(fabs(averaged.x-original.x) <= 2*info.transform[1] &&
          fabs(averaged.y-original.y) <= -2*info.transform[5])) return;
  }
  x=nx; y=ny; total=nt;
}

struct Sample { double u, v, px, py; };
struct Accumulator { float x, y, weight; uint32_t reason; };

__device__ inline bool sample(const GeolocationGrid &g, const GeolocationPlanningInfo &info,
                              double u, double v, Sample &out) {
  Pair world;
  if (!forward_lattice(g,u,v,info.geographic,world)) return false;
  double px=(world.x-info.transform[0])/info.transform[1];
  double py=(world.y-info.transform[3])/info.transform[5];
  if (!isfinite(px) || !isfinite(py) || px < -1 || py < -1 ||
      px >= double(info.width)+1 || py >= double(info.height)+1) return false;
  out={u,v,px,py};
  return true;
}

__device__ __noinline__ void accumulate(Arena &arena, const GeolocationGrid &g,
    const GeolocationPlanningInfo &info, const Sample &s, size_t column, size_t row,
    Accumulator &a) {
  if (a.reason) return;
  const int64_t ix=int64_t(floor(s.px)), iy=int64_t(floor(s.py));
  bool own=int64_t(column)==ix && int64_t(row)==iy;
  if (!own && a.weight==1.f) return;
  bool found=false;
  arena.reason=geolocation_numeric::None;
  if (ix>=0 && iy>=0 && ix<int64_t(info.width) && iy<int64_t(info.height)) {
    Pair query{info.transform[0]+double(ix)*info.transform[1],
               info.transform[3]+double(iy)*info.transform[5]}, solved;
    int outer=info.geographic && fabs(query.x)>=180 ? 2 : 1;
    for (int c=0; c<outer; ++c) {
      if (c) query.x += query.x>=180 ? -360 : 360;
      for (int sx=-1; !found && sx<=0; ++sx) {
        for (int sy=-1; !found && sy<=0; ++sy) {
          int match=quad(arena,g,info.geographic,int64_t(floor(s.u))+sx,
                         int64_t(floor(s.v))+sy,query,solved,own);
          if (match==-2) break;
          if (match<0) { a.reason=arena.reason; return; }
          if (match) {
            found=true;
            if (own) { a.x=float(solved.x); a.y=float(solved.y); a.weight=1; }
          }
        }
      }
    }
  }
  if (found || a.weight==1.f) return;
  double wx = int64_t(column)==ix ? 1-(s.px-double(ix)) : s.px-double(ix);
  double wy = int64_t(row)==iy ? 1-(s.py-double(iy)) : s.py-double(iy);
  update_seed(g,info,s.u,s.v,wx*wy,a.x,a.y,a.weight);
}

constexpr int fill_radius=3, smoothing_radius=1;
constexpr int cache_side=2*(2*(fill_radius+smoothing_radius)+2);

struct Seeds {
  Arena &arena;
  const GeolocationGrid &grid;
  const GeolocationPlanningInfo &info;
  const Seed *raw;
  mutable int64_t cached_x=-1, cached_y=-1;
  mutable Accumulator cache[cache_side*cache_side];
  __device__ Seeds(Arena &a,const GeolocationGrid &g,const GeolocationPlanningInfo &i,const Seed *s)
      :arena(a),grid(g),info(i),raw(s) {}

  __device__ inline bool contains(int64_t x,int64_t y) const {
    return cached_x>=0 && x>=cached_x && y>=cached_y &&
           x<cached_x+cache_side && y<cached_y+cache_side;
  }
  __device__ inline void prepare(int64_t x,int64_t y,bool square=false) const {
    constexpr int halo=fill_radius+smoothing_radius;
    if (!raw && (!contains(max(int64_t(0),x-halo),max(int64_t(0),y-halo)) ||
                 !contains(min(int64_t(info.width)-1,x+halo+(square?1:0)),
                           min(int64_t(info.height)-1,y+halo+(square?1:0))))) reconstruct(x,y);
  }
  __device__ __noinline__ void reconstruct(int64_t x, int64_t y) const {
    cached_x=max(int64_t(0),x-cache_side/2+1);
    cached_y=max(int64_t(0),y-cache_side/2+1);
    for (auto &a : cache) a={0,0,0,0};
    constexpr double step=lattice_step;
    RangeCursor cy(grid.node_height);
    for (size_t by=0; by<(grid.node_height-1)/1024+1; ++by) {
      auto yr=cy.next();
      RangeCursor cx(grid.node_width);
      for (size_t bx=0; bx<(grid.node_width-1)/1024+1; ++bx) {
        auto xr=cx.next();
        for (double v=yr.first; v<yr.end; v+=step) for (double u=xr.first; u<xr.end; u+=step) {
          Sample s;
          if (!sample(grid,info,u,v,s)) continue;
          int64_t ix=int64_t(floor(s.px)), iy=int64_t(floor(s.py));
          for (int dy=0; dy<2; ++dy) for (int dx=0; dx<2; ++dx) {
            int64_t i=ix+dx, j=iy+dy;
            if (i<cached_x || j<cached_y || i>=cached_x+cache_side || j>=cached_y+cache_side ||
                i>=int64_t(info.width) || j>=int64_t(info.height)) continue;
            accumulate(arena,grid,info,s,size_t(i),size_t(j),
                       cache[(j-cached_y)*cache_side+i-cached_x]);
          }
        }
      }
    }
    arena.reason=geolocation_numeric::None;
  }
  __device__ __noinline__ Seed get(int64_t x, int64_t y) const {
    if (x<0 || y<0 || x>=int64_t(info.width) || y>=int64_t(info.height)) return missing();
    if (raw) return raw[size_t(y)*info.width+size_t(x)];
    if (!contains(x,y))
      reconstruct(x,y);
    auto a=cache[(y-cached_y)*cache_side+x-cached_x];
    if (a.reason || !(a.weight>0)) return missing(a.reason);
    return {a.x/a.weight,a.y/a.weight,0};
  }
};

__device__ __noinline__ float filled_axis(const Seeds &seeds, int64_t x, int64_t y,
                                          int axis, uint32_t &reason) {
  auto at = [&](int64_t i, int64_t j) {
    auto seed=seeds.get(i,j); if (seed.reason) reason=seed.reason;
    return axis ? seed.y : seed.x;
  };
  float original=at(x,y);
  if (original!=missing_seed || reason) return original;
  double distances[4]={4,4,4,4}; float values[4]={};
  for (int step=0; step<=3; ++step) {
    for (int side=0; side<2; ++side) {
      if (side && !step) continue;
      int64_t column=min(max(x+(side ? step : -step),int64_t(0)),int64_t(seeds.info.width)-1);
      for (int vertical=0; vertical<2; ++vertical) {
        int quadrant=2*side+vertical;
        for (int dy=vertical ? 1 : 0; dy<=3; ++dy) {
          int64_t row=y+(vertical ? dy : -dy);
          if (row<0 || row>=int64_t(seeds.info.height)) break;
          float value=at(column,row);
          if (reason) return missing_seed;
          if (value==missing_seed) continue;
          double distance=double((column-x)*(column-x)+dy*dy);
          if (distance<distances[quadrant]*distances[quadrant]) {
            distances[quadrant]=sqrt(distance); values[quadrant]=value;
          }
          break;
        }
      }
    }
  }
  double sum=0,total=0;
  for (int q=0; q<4; ++q) if (distances[q]<=3) {
    double weight=1/distances[q]; sum+=weight*values[q]; total+=weight;
  }
  return total ? float(sum/total) : missing_seed;
}

__device__ __noinline__ Seed smoothed_seed(const Seeds &seeds, int64_t x, int64_t y) {
  if (x<0 || y<0 || x>=int64_t(seeds.info.width) || y>=int64_t(seeds.info.height)) return missing();
  seeds.prepare(x,y);
  auto seed=seeds.get(x,y);
  if (seed.reason) return seed;
  for (int axis=0; axis<2; ++axis) {
    float &value=axis ? seed.y : seed.x;
    if (value!=missing_seed) continue;
    value=filled_axis(seeds,x,y,axis,seed.reason);
    if (seed.reason || value==missing_seed || !y || y+1==int64_t(seeds.info.height)) continue;
    double total=0; int count=0;
    for (int j=-1; j<=1; ++j) for (int i=-1; i<=1; ++i) {
      if (x+i<0 || x+i>=int64_t(seeds.info.width)) continue;
      float v=filled_axis(seeds,x+i,y+j,axis,seed.reason);
      if (v!=missing_seed) { total+=v; ++count; }
    }
    if (count) value=float(total/count);
  }
  return seed;
}

__device__ __noinline__ Seed final_seed(const Seeds &seeds, int64_t x, int64_t y) {
  auto seed=smoothed_seed(seeds,x,y);
  if (seed.reason || seed.x!=missing_seed) return seed;
  int64_t left=x-1,right=x+1;
  Seed a=missing(),b=missing();
  for (;left>=0;--left) { a=smoothed_seed(seeds,left,y); if(a.reason || a.x!=missing_seed) break; }
  for (;right<int64_t(seeds.info.width);++right) {
    b=smoothed_seed(seeds,right,y); if(b.reason || b.x!=missing_seed) break;
  }
  if (a.reason || b.reason) return missing(a.reason ? a.reason : b.reason);
  if (left<0 || right>=int64_t(seeds.info.width) || fabsf(a.x-b.x)>2 || fabsf(a.y-b.y)>2) return seed;
  float alpha=float(x-left)/float(right-left);
  return {(1-alpha)*a.x+alpha*b.x,(1-alpha)*a.y+alpha*b.y,0};
}

__device__ __noinline__ int inverse(const Seeds &seeds, Pair query, Pair &result) {
  const auto &info=seeds.info;
  double x=(query.x-info.transform[0])/info.transform[1];
  double y=(query.y-info.transform[3])/info.transform[5];
  if (!(x>=0 && y>=0 && x+1<double(info.width) && y+1<double(info.height))) return 0;
  int64_t i=int64_t(x),j=int64_t(y);
  seeds.prepare(i,j,true);
  Seed nodes[4];
  for (int n=0;n<4;++n) {
    nodes[n]=final_seed(seeds,i+(n&1),j+(n>>1));
    if (nodes[n].reason) { seeds.arena.reason=nodes[n].reason; return -1; }
  }
  if (nodes[0].x==missing_seed) return 0;
  auto interpolate=[&](bool vertical) {
    double p=vertical ? nodes[0].y : nodes[0].x;
    double q=vertical ? nodes[1].y : nodes[1].x;
    double r=vertical ? nodes[2].y : nodes[2].x;
    double s=vertical ? nodes[3].y : nodes[3].x;
    if (nodes[1].x!=missing_seed && nodes[2].x!=missing_seed && nodes[3].x!=missing_seed)
      return (1-(y-double(j)))*(p+(x-double(i))*(q-p))+(y-double(j))*(r+(x-double(i))*(s-r));
    if (nodes[1].x!=missing_seed) return p+(x-double(i))*(q-p);
    if (nodes[2].x!=missing_seed) return p+(y-double(j))*(r-p);
    return p;
  };
  double u=(interpolate(false)-seeds.grid.offsets[0])/seeds.grid.steps[0]-(seeds.grid.center?.5:0.);
  double v=(interpolate(true)-seeds.grid.offsets[1])/seeds.grid.steps[1]-(seeds.grid.center?.5:0.);
  if (!isfinite(u) || !isfinite(v) || fabs(u)>double(INT64_MAX/2) || fabs(v)>double(INT64_MAX/2)) {
    seeds.arena.reason=geolocation_numeric::NonFinite; return -1;
  }
  int64_t column=int64_t(floor(u)),row=int64_t(floor(v));
  int radius=info.geographic && fabs(query.y)>=85 ? 5 : 3;
  for (int r=0;r<=radius;++r) for(int iter=0;iter<(r?8*r:1);++iter) {
    int sx=!r?0:iter<2*r?-r+iter:iter<4*r?r:iter<6*r?r-(iter-4*r):-r;
    int sy=!r?0:iter<2*r?r:iter<4*r?r-(iter-2*r):iter<6*r?-r:-r+(iter-6*r);
    int64_t cx=column+sx,cy=row+sy;
    if (cx>=int64_t(seeds.grid.node_width) || cy>=int64_t(seeds.grid.node_height) || (cx< -1 && cy< -1)) continue;
    int match=quad(seeds.arena,seeds.grid,info.geographic,cx,cy,query,result,true);
    if (match==-2) continue;
    if (match) return match;
  }
  return 0;
}
} // namespace geolocation_planning
