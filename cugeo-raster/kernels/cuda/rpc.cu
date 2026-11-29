// SPDX-FileCopyrightText: Copyright (c) 2003, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2009-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// RPC initialization, iteration and DEM sampling adapt GDAL v3.8.4
// alg/gdal_rpc.cpp; see THIRD_PARTY_NOTICES.md.

#include "rpc.cuh"
#include "cugeo/raster/rpc_cuda_internal.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace {
__device__ bool node(const cugeo_rpc_cuda_params &p, long long x, long long y, double &v) {
  if (x < 0 || y < 0 || x >= p.width || y >= p.height) return false;
  const size_t xx=static_cast<size_t>(x), yy=static_cast<size_t>(y);
  const double *nodes=nullptr;
  const size_t *w=nullptr;
  for (unsigned j=0;j<2;++j) {
    const size_t *candidate=p.node_windows+4*j;
    if (xx>=candidate[0] && yy>=candidate[1] && xx<candidate[2] && yy<candidate[3]) {
      nodes=j ? p.nodes_aux : p.nodes;
      w=candidate;
      break;
    }
  }
  if (!nodes) return false;
  v=nodes[(yy-w[1])*(w[2]-w[0])+xx-w[0]];
  return !((p.flags & 1) && (p.nodata == v || fabs(p.nodata-v) < static_cast<double>(FLT_EPSILON)*fabs(p.nodata+v)*2.));
}
__device__ double spline(double v) {
  const double a=fmax(v+2.,0.), b=fmax(v+1.,0.), c=fmax(v,0.), d=fmax(v-1.,0.);
  return (a*a*a-4.*b*b*b+6.*c*c*c-4.*d*d*d)/6.;
}
__device__ bool sample(const cugeo_rpc_cuda_params &p, double column, double row, double &v) {
  if (!isfinite(column) || !isfinite(row) || column <= -1. || row <= -1. || column >= static_cast<double>(p.width) || row >= static_cast<double>(p.height)) return false;
  const long long x=static_cast<long long>(column-0.5), y=static_cast<long long>(row-0.5);
  const double dx=column-0.5-x, dy=row-0.5-y;
  if (p.interpolation == 2 && x >= 1 && y >= 1 && x+2 < p.width && y+2 < p.height) {
    double sum=0., weight=0.;
    for (int j=-1;j<=2;++j) for (int i=-1;i<=2;++i) {
      double raw;
      if (node(p,x+i,y+j,raw)) {
        const double w=spline(i-dx)*spline(j-dy);
        sum+=raw*w; weight+=w;
      }
    }
    v=sum/weight; return weight != 0.;
  }
  if (p.interpolation != 0 && x >= 0 && y >= 0 && x+1 < p.width && y+1 < p.height) {
    double a,b,c,d;
    if (!node(p,x,y,a) || !node(p,x+1,y,b) || !node(p,x,y+1,c) || !node(p,x+1,y+1,d)) return false;
    v=(a*(1.-dx)+b*dx)*(1.-dy)+(c*(1.-dx)+d*dx)*dy;
    return true;
  }
  return node(p,static_cast<long long>(column),static_cast<long long>(row),v);
}
__global__ void transform(cugeo_rpc_cuda_params p, uint32_t stage) {
  for (size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       i<p.count; i+=static_cast<size_t>(gridDim.x)*blockDim.x) {
    if (stage == 0) {
      p.dem_x[i]=p.x[i]; p.dem_y[i]=p.y[i]; p.heights[i]=0.;
      p.status[i]=(!isfinite(p.x[i]) || !isfinite(p.y[i]) || !isfinite(p.z[i])) ? 1 : 0; p.coordinate_status[i]=0;
    } else if (stage == 1) {
      if (p.status[i]) continue;
      if (p.coordinate_status[i]) { p.status[i]=4; continue; }
      const double x=p.dem_x[i], y=p.dem_y[i];
      const double column=p.inverse[0]+p.inverse[1]*x+p.inverse[2]*y;
      const double row=p.inverse[3]+p.inverse[4]*x+p.inverse[5]*y;
      double raw;
      bool valid=sample(p,column,row,raw);
      if (!valid && (p.flags & 4) && (x>=180. || x<=-180.)) {
        const double shifted=x+(x>=180. ? -360. : 360.);
        p.dem_x[i]=shifted;
        valid=sample(p,p.inverse[0]+p.inverse[1]*shifted+p.inverse[2]*y,
                       p.inverse[3]+p.inverse[4]*shifted+p.inverse[5]*y,raw);
      }
      if (!valid) {
        if (!(p.flags & 2)) { p.status[i]=3; continue; }
        raw=p.missing;
      }
      if (!isfinite(raw)) { p.status[i]=1; continue; }
      p.heights[i]=p.height_scale*raw;
    } else {
      uint8_t status=p.status[i];
      if (!status && p.coordinate_status[i]) status=4;
      double column=nan(""), row=nan("");
      const double h=p.z[i]+p.height_offset+p.heights[i];
      if (!status && !cugeo_rpc_evaluate(p.rpc,p.correction,p.x[i],p.y[i],h,column,row)) status=1;
      p.out_x[i]=status ? nan("") : column;
      p.out_y[i]=status ? nan("") : row;
      p.status[i]=status;
    }
  }
}
__global__ void warp_fields(double *z, uint8_t *status, const uint8_t *coordinates,
                           size_t count, uint32_t finish) {
  for (size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       i<count; i+=static_cast<size_t>(gridDim.x)*blockDim.x) {
    if (!finish) {
      z[i]=0.;
    } else {
      const uint8_t cause=status[i];
      status[i]=coordinates && coordinates[i] ? 3 :
          cause == 0 ? 0 : cause == 3 ? 4 : cause == 4 ? 3 : 5;
    }
  }
}

struct DemBounds {
  size_t ranges[8];
  __host__ __device__ DemBounds() : ranges{SIZE_MAX,SIZE_MAX,0,0,SIZE_MAX,SIZE_MAX,0,0} {}
};
struct MergeDemBounds {
  __host__ __device__ DemBounds operator()(DemBounds a, const DemBounds &b) const {
    for (unsigned i=0;i<8;i+=4) {
      a.ranges[i]=a.ranges[i]<b.ranges[i] ? a.ranges[i] : b.ranges[i];
      a.ranges[i+1]=a.ranges[i+1]<b.ranges[i+1] ? a.ranges[i+1] : b.ranges[i+1];
      a.ranges[i+2]=a.ranges[i+2]>b.ranges[i+2] ? a.ranges[i+2] : b.ranges[i+2];
      a.ranges[i+3]=a.ranges[i+3]>b.ranges[i+3] ? a.ranges[i+3] : b.ranges[i+3];
    }
    return a;
  }
};
struct DemPointBounds {
  cugeo_rpc_cuda_params p;
  __device__ void range(double longitude, double latitude, size_t *out) const {
    const double column=p.inverse[0]+p.inverse[1]*longitude+p.inverse[2]*latitude;
    const double row=p.inverse[3]+p.inverse[4]*longitude+p.inverse[5]*latitude;
    if (!isfinite(column) || !isfinite(row) || column<=-1. || row<=-1. ||
        column>=static_cast<double>(p.width) || row>=static_cast<double>(p.height)) return;
    const long long x=static_cast<long long>(column-.5), y=static_cast<long long>(row-.5);
    if (p.interpolation==2 && x>=1 && y>=1 && x+2<p.width && y+2<p.height) {
      out[0]=x-1;out[1]=y-1;out[2]=x+3;out[3]=y+3;
    } else if (p.interpolation!=0 && x>=0 && y>=0 && x+1<p.width && y+1<p.height) {
      out[0]=x;out[1]=y;out[2]=x+2;out[3]=y+2;
    } else {
      out[0]=static_cast<long long>(column);out[1]=static_cast<long long>(row);
      out[2]=out[0]+1;out[3]=out[1]+1;
    }
  }
  __device__ DemBounds operator()(size_t i) const {
    DemBounds result;
    if (p.status[i] || p.coordinate_status[i]) return result;
    const double x=p.dem_x[i], y=p.dem_y[i];
    range(x,y,result.ranges);
    if ((p.flags&4) && (x>=180. || x<=-180.))
      range(x+(x>=180. ? -360. : 360.), y, result.ranges+4);
    return result;
  }
};
}
extern "C" int cugeo_raster_rpc_dem_bounds_impl(const cugeo_rpc_cuda_params *p,
    void *scratch, size_t *bytes, void *result, uintptr_t stream) noexcept {
  using Iterator=thrust::transform_iterator<DemPointBounds,thrust::counting_iterator<size_t>>;
  Iterator input(thrust::counting_iterator<size_t>(0),DemPointBounds{*p});
  return cub::DeviceReduce::Reduce(scratch,*bytes,input,static_cast<DemBounds *>(result),
      p->count,MergeDemBounds{},DemBounds{},reinterpret_cast<cudaStream_t>(stream));
}
extern "C" int cugeo_raster_rpc_warp_fields_impl(double *z, uint8_t *status,
    const uint8_t *coordinates, size_t count, uint32_t finish, uintptr_t stream) noexcept {
  if (!count) return cudaSuccess;
  const size_t blocks=(count-1)/256+1;
  warp_fields<<<static_cast<unsigned>(blocks<65535?blocks:65535),256,0,
      reinterpret_cast<cudaStream_t>(stream)>>>(z,status,coordinates,count,finish);
  return cudaPeekAtLastError();
}
extern "C" int cugeo_raster_rpc_cuda_launch_impl(const cugeo_rpc_cuda_params *p, uint32_t stage, uintptr_t stream) noexcept {
  if (!p || stage>2) return cudaErrorInvalidValue;
  if (!p->count) return cudaSuccess;
  const size_t blocks=(p->count-1)/256+1;
  transform<<<static_cast<unsigned>(blocks<65535?blocks:65535),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(*p,stage);
  return cudaPeekAtLastError();
}
