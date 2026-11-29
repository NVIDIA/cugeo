// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/detail/terrain_ray.cuh>
#include <cstddef>

struct PhysicalGrid {
  const double *rows;
  const double *raw;
  const double *heights;
  const double *tree;
  const double *metadata;
  double *output;
  unsigned char *status;
  size_t width, height, raw_count;
  double pixel_offset, pixel_step;
  int tiles;
};

__device__ cugeo_terrain::V direction(const double *m, const double *v) {
  return {m[3]*v[0]+m[4]*v[1]+m[5]*v[2],
          m[6]*v[0]+m[7]*v[1]+m[8]*v[2],
          m[9]*v[0]+m[10]*v[1]+m[11]*v[2]};
}

__global__ void physical_direct(PhysicalGrid grid) {
  using namespace cugeo_terrain;
  const size_t count = grid.width * grid.height;
  for (size_t k = size_t(blockIdx.x)*blockDim.x+threadIdx.x; k < count;
       k += size_t(blockDim.x)*gridDim.x) {
    const double *row = grid.rows + (k/grid.width)*12;
    const double pixel = grid.pixel_offset + (double(k%grid.width)+0.5)*grid.pixel_step-0.5;
    double ground[3] = {NAN,NAN,NAN};
    unsigned char status = 5;
    if (isfinite(pixel)) {
      const size_t first = size_t(fmax(0., fmin(floor(pixel), double(grid.raw_count-2))));
      V u = direction(row, grid.raw+first*3), v = direction(row, grid.raw+(first+1)*3);
      double a = 1.0-(pixel-double(first)), b = pixel-double(first);
      V ray = add(mul(u, a/norm(u)), mul(v, b/norm(v)));
      ray = mul(ray, 1.0/norm(ray));
      const double values[6] = {row[0], row[1], row[2], ray.x,ray.y,ray.z};
      locate(grid.heights, grid.tree, grid.metadata, grid.tiles, values, ground, &status);
    }
    grid.output[k] = status == 0 ? ground[0] : -32768.;
    grid.output[count+k] = ground[1];
    grid.output[2*count+k] = ground[2];
    grid.status[k] = status;
  }
}

extern "C" int cugeo_sentinel2_physical_direct(const PhysicalGrid *grid, size_t stream) {
  const size_t count = grid->width*grid->height;
  const size_t required = count/256 + (count%256 != 0);
  const unsigned blocks = unsigned(required > 65535 ? 65535 : required);
  physical_direct<<<blocks,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(*grid);
  return int(cudaGetLastError());
}

extern "C" unsigned cugeo_sentinel2_physical_layout(size_t *values, size_t capacity) {
  const size_t layout[] = {sizeof(PhysicalGrid), offsetof(PhysicalGrid, rows), offsetof(PhysicalGrid, raw),
    offsetof(PhysicalGrid, heights),offsetof(PhysicalGrid,tree),offsetof(PhysicalGrid,metadata),
    offsetof(PhysicalGrid,output),offsetof(PhysicalGrid,status),offsetof(PhysicalGrid,width),
    offsetof(PhysicalGrid,height),offsetof(PhysicalGrid,raw_count),offsetof(PhysicalGrid,pixel_offset),
    offsetof(PhysicalGrid,pixel_step),offsetof(PhysicalGrid,tiles),cugeo_terrain::DEVICE_INTERFACE};
  if (!values || capacity != sizeof(layout)/sizeof(layout[0])) return 1;
  for (size_t i=0; i<capacity; ++i) values[i]=layout[i];
  return 0;
}

extern "C" int cugeo_sentinel2_physical_prepare_device() {
  cudaFuncAttributes attributes;
  return int(cudaFuncGetAttributes(&attributes, physical_direct));
}
