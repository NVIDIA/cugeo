// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cmath>
#include <cstddef>

namespace cugeo::raster::terrain {
struct LinearAxis {
  size_t lower, upper;
  double fraction;
};
__device__ inline bool linear_axis(double coordinate, size_t count, LinearAxis &a) {
  if (!isfinite(coordinate) || coordinate < 0 || coordinate > double(count - 1))
    return false;
  a.lower = size_t(floor(coordinate));
  a.fraction = coordinate - double(a.lower);
  a.upper = a.fraction == 0 ? a.lower : a.lower + 1;
  return a.upper < count;
}
template<class Load>
__device__ bool bilinear(double x, double y, size_t width, size_t height,
                        Load load, double &value) {
  LinearAxis a, b;
  if (!width || !height || !linear_axis(x, width, a) || !linear_axis(y, height, b))
    return false;
  double tl, tr, bl, br;
  if (!load(b.lower, a.lower, tl)) return false;
  if (a.upper == a.lower) tr=tl;
  else if (!load(b.lower, a.upper, tr)) return false;
  if (b.upper == b.lower) bl=tl;
  else if (!load(b.upper, a.lower, bl)) return false;
  if (a.upper == a.lower) br=bl;
  else if (b.upper == b.lower) br=tr;
  else if (!load(b.upper, a.upper, br)) return false;
  value=(tl*(1-a.fraction)+tr*a.fraction)*(1-b.fraction)+
        (bl*(1-a.fraction)+br*a.fraction)*b.fraction;
  return isfinite(value);
}
__device__ inline void cubic_weights(double x, double w[4]) {
  const double t=x-floor(x), u=1-t;
  w[0]=u*u*u/6;
  w[1]=(3*t*t*t-6*t*t+4)/6;
  w[2]=(-3*t*t*t+3*t*t+3*t+1)/6;
  w[3]=t*t*t/6;
}
__device__ inline size_t mirror(long long index, size_t count) {
  if (count == 1) return 0;
  const long long period=2*static_cast<long long>(count-1);
  index%=period;
  if (index<0) index+=period;
  return size_t(index < static_cast<long long>(count) ? index : period-index);
}
// Constant mode rejects coordinates outside the nodal extent; the cubic
// footprint within that extent uses whole-sample mirror extension, as ndimage.
template<class Load>
__device__ bool cubic_bspline(double x, double y, size_t width, size_t height,
                             Load load, double &value) {
  if (!width || !height || !isfinite(x) || !isfinite(y) || x<0 || y<0 ||
      x>double(width-1) || y>double(height-1)) return false;
  double wx[4],wy[4]; cubic_weights(x,wx); cubic_weights(y,wy);
  const long long left=static_cast<long long>(floor(x))-1;
  const long long top=static_cast<long long>(floor(y))-1;
  value=0;
  for(int j=0;j<4;j++) for(int i=0;i<4;i++) {
    double v;
    if (!load(mirror(top+j,height),mirror(left+i,width),v)) return false;
    value+=v*wx[i]*wy[j];
  }
  return isfinite(value);
}
}
