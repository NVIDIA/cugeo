// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "bilinear.cuh"
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cstdint>

namespace {
struct Window {
  size_t x, y, right, bottom;
  __host__ __device__ Window() : x(SIZE_MAX), y(SIZE_MAX), right(0), bottom(0) {}
};
struct Union {
  __host__ __device__ Window operator()(Window a, const Window &b) const {
    a.x=a.x<b.x ? a.x : b.x;
    a.y=a.y<b.y ? a.y : b.y;
    a.right=a.right>b.right ? a.right : b.right;
    a.bottom=a.bottom>b.bottom ? a.bottom : b.bottom;
    return a;
  }
};
struct Footprint {
  const double *x, *y;
  const uint8_t *status;
  size_t width, height;
  uint32_t interpolation;
  __device__ Window operator()(size_t i) const {
    Window result;
    if (status[i]) return result;
    const double sx=x[i], sy=y[i];
    if (!(sx>=0. && sy>=0. && sx<static_cast<double>(width) && sy<static_cast<double>(height))) return result;
    size_t x0,x1,y0,y1;
    if (interpolation==1 || width==1 || height==1) {
      x0=x1=static_cast<size_t>(floor(sx));
      y0=y1=static_cast<size_t>(floor(sy));
    } else {
      double wx,wy;
      if (!cugeo_raster_sampling::bilinear_axis(sx,width,x0,x1,wx) ||
          !cugeo_raster_sampling::bilinear_axis(sy,height,y0,y1,wy)) return result;
    }
    result.x=x0;result.y=y0;result.right=x1+1;result.bottom=y1+1;
    return result;
  }
};

__global__ void pixel_coordinates(double *x, double *y, uint8_t *out_status,
    const uint8_t *status, size_t count, double a, double b, double c,
    double d, double e, double f) {
  const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
  if (i>=count) return;
  const double sx=x[i],sy=y[i];
  const uint8_t cause=status && status[i] ? 3 : 0;
  x[i]=a+b*sx+c*sy;y[i]=d+e*sx+f*sy;out_status[i]=cause;
}

__global__ void scatter_status(const uint8_t *tile, size_t x, size_t y,
    size_t width, size_t height, size_t output_width, uint8_t *status) {
  const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
  if (i<width*height) status[(y+i/width)*output_width+x+i%width]=tile[i];
}

__global__ void pack_status(const uint8_t *status,uint8_t *bits,
    size_t x,size_t y,size_t width,size_t height,size_t output_width) {
  const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
  const size_t slots=(width+14)/8;
  const size_t row=i/slots;
  if (row>=height) return;
  const size_t first=(y+row)*output_width+x;
  const size_t byte=first/8+i%slots;
  if (byte>(first+width-1)/8) return;
  // Adjacent tile rows can share a bitmap byte; its first row owns all bits.
  if (row && byte==(first-output_width+width-1)/8) return;
  uint8_t value=0,covered=0;
  for (size_t bit=0;bit<8;++bit) {
    const size_t pixel=byte*8+bit;
    const size_t py=pixel/output_width,px=pixel%output_width;
    if (py>=y && py-y<height && px>=x && px-x<width) {
      const uint8_t mask=uint8_t(1u<<bit);
      covered|=mask;
      if (status[pixel]==0) value|=mask;
    }
  }
  if (covered!=0xff) value|=bits[byte]&uint8_t(~covered);
  bits[byte]=value;
}
}

extern "C" int cugeo_raster_cuda_pack_status_impl(const uint8_t *status,
    uint8_t *bits,size_t x,size_t y,size_t width,size_t height,
    size_t output_width,uintptr_t stream) noexcept {
  pack_status<<<(height*((width+14)/8)+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      status,bits,x,y,width,height,output_width);
  return cudaGetLastError();
}

extern "C" int cugeo_raster_cuda_pixel_coordinates_impl(double *x, double *y,
    uint8_t *out_status,const uint8_t *status,size_t count,const double *affine,
    uintptr_t stream) noexcept {
  pixel_coordinates<<<(count+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      x,y,out_status,status,count,affine[0],affine[1],affine[2],affine[3],affine[4],affine[5]);
  return cudaGetLastError();
}

extern "C" int cugeo_raster_cuda_scatter_status_impl(const uint8_t *tile,
    size_t x,size_t y,size_t width,size_t height,size_t output_width,uint8_t *status,
    uintptr_t stream) noexcept {
  scatter_status<<<(width*height+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      tile,x,y,width,height,output_width,status);
  return cudaGetLastError();
}

extern "C" int cugeo_raster_cuda_source_window_impl(const double *x, const double *y,
    const uint8_t *status, size_t count, size_t width, size_t height,
    uint32_t interpolation, void *scratch, size_t *bytes, void *result,
    uintptr_t stream) noexcept {
  using Iterator=thrust::transform_iterator<Footprint,thrust::counting_iterator<size_t>>;
  Iterator input(thrust::counting_iterator<size_t>(0),Footprint{x,y,status,width,height,interpolation});
  return cub::DeviceReduce::Reduce(scratch,*bytes,input,static_cast<Window *>(result),
      count,Union{},Window{},reinterpret_cast<cudaStream_t>(stream));
}
