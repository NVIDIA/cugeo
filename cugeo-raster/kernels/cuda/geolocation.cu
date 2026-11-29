// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geolocation_numeric.cuh"
#include <cuda_runtime.h>

namespace {
__global__ void geolocation_bounds_box(const BoundsCell *cells, BoundsResult *results,
                                      size_t count, size_t workers, BoundsSlot *arena, uint32_t cap) {
  size_t worker = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (worker >= workers) return;
  for (size_t i = worker; i < count;) {
    BoundsResult result{};
    result.reason = geolocation_numeric::world_bounds(cells[i], arena + worker * 16, result.bounds, cap);
    result.kind = result.reason ? 2 : 1;
    if (result.reason) for (auto &axis : result.bounds) for (auto &v : axis) v = 0.0;
    results[i] = result;
    if (count - i <= workers) break;
    i += workers;
  }
}
}
extern "C" size_t cugeo_raster_geolocation_bounds_arena_bytes(size_t workers) {
  return workers > SIZE_MAX / (16 * sizeof(BoundsSlot)) ? 0 : workers * 16 * sizeof(BoundsSlot);
}
extern "C" void cugeo_raster_geolocation_bounds_layout(size_t *v) {
  const size_t values[] = {sizeof(BoundsCell), alignof(BoundsCell), offsetof(BoundsCell, nodes),
    offsetof(BoundsCell, parameters), sizeof(BoundsResult), alignof(BoundsResult),
    offsetof(BoundsResult, bounds), offsetof(BoundsResult, kind), offsetof(BoundsResult, reason),
    offsetof(BoundsResult, reserved[0]), offsetof(BoundsResult, reserved[1]), sizeof(BoundsSlot),
    alignof(BoundsSlot), offsetof(BoundsSlot, terms), offsetof(BoundsSlot, len), offsetof(BoundsSlot, padding)};
  for (size_t i = 0; i < sizeof(values) / sizeof(*values); ++i) v[i] = values[i];
}
extern "C" int cugeo_raster_geolocation_bounds_launch(
    const BoundsCell *cells, BoundsResult *results, size_t count, size_t workers,
    BoundsSlot *arena, uint32_t capacity, uintptr_t stream) {
  geolocation_bounds_box<<<static_cast<unsigned>((workers + 63) / 64), 64, 0,
    reinterpret_cast<cudaStream_t>(stream)>>>(cells, results, count, workers, arena, capacity);
  return cudaPeekAtLastError();
}

#include "geolocation_inverse.cuh"
namespace {
__global__ void geolocation_inverse_map(GeolocationGrid grid, double *x, double *y,
    uint8_t *status, double *source_bounds, GeolocationDetail *details, size_t count, size_t workers,
    double *workspace, GeolocationWorkerReport *reports, bool bilinear) {
  size_t worker = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (worker >= workers) return;
  geolocation_inverse::Arena arena{workspace + worker * geolocation_inverse::slot_count * geolocation_inverse::slot_terms};
  for (size_t row = worker; row < count;) {
    double q[2] = {x[row], y[row]}, result[2] = {NAN, NAN};
    geolocation_inverse::Interval bounds[2] = {{NAN, NAN}, {NAN, NAN}};
    arena.reason = geolocation_numeric::None;
    arena.classification = 4;
    uint8_t s = status[row] ? 3 : geolocation_inverse::query(arena, grid, q,
      bilinear && grid.source_width > 1 && grid.source_height > 1, result, bounds);
    if (arena.exhausted) s = 3;
    x[row] = s ? NAN : result[0]; y[row] = s ? NAN : result[1]; status[row] = s;
    if (details) details[row] = {arena.reason, arena.classification};
    if (source_bounds) for (int k = 0; k < 2; ++k) {
      source_bounds[4 * row + 2 * k] = s ? NAN : bounds[k].lo;
      source_bounds[4 * row + 2 * k + 1] = s ? NAN : bounds[k].hi;
    }
    if (count - row <= workers) break;
    row += workers;
  }
  reports[worker] = {uint32_t(arena.exhausted), arena.peak};
}
}
extern "C" size_t cugeo_raster_geolocation_inverse_worker_bytes() { return geolocation_inverse::worker_bytes; }
extern "C" int cugeo_raster_geolocation_inverse_launch(
    const GeolocationGrid *grid, double *x, double *y, uint8_t *status,
    double *source_bounds, GeolocationDetail *details, size_t count, size_t workers,
    void *arena, GeolocationWorkerReport *reports, uint32_t interpolation, uintptr_t stream) {
  if (!workers || reinterpret_cast<uintptr_t>(arena) % alignof(BoundsSlot) != 0)
    return cudaErrorInvalidValue;
  geolocation_inverse_map<<<static_cast<unsigned>((workers + 31) / 32), 32, 0,
    reinterpret_cast<cudaStream_t>(stream)>>>(*grid, x, y, status, source_bounds, details,
      count, workers, static_cast<double *>(arena), reports, interpolation == 2);
  return cudaPeekAtLastError();
}

namespace {
template<class Kernel>
int geolocation_resources(Kernel kernel,GeolocationResources *out) {
  cudaFuncAttributes attributes{};
  cudaDeviceProp properties{};
  int device = 0, blocks = 0;
  cudaError_t result = cudaGetDevice(&device);
  if (result == cudaSuccess) result = cudaGetDeviceProperties(&properties, device);
  if (result == cudaSuccess) result = cudaFuncGetAttributes(&attributes, kernel);
  if (result == cudaSuccess) result = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, kernel, 32, 0);
  if (result != cudaSuccess) return result;
  *out = {attributes.localSizeBytes, uint32_t(attributes.numRegs), 32,
      uint32_t(properties.multiProcessorCount), uint32_t(blocks)};
  return cudaSuccess;
}

}
extern "C" int cugeo_raster_geolocation_inverse_resources(GeolocationResources *out) {
  return geolocation_resources(geolocation_inverse_map,out);
}

extern "C" int cugeo_raster_geolocation_inverse_preload(size_t workers, uintptr_t stream_value) {
  const size_t blocks = workers / 32 + (workers % 32 != 0);
  if (blocks == 0 || blocks > UINT32_MAX) return cudaErrorInvalidValue;
  const auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  geolocation_inverse_map<<<static_cast<unsigned>(blocks), 32, 0, stream>>>(GeolocationGrid{},
      nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, false);
  const cudaError_t result = cudaPeekAtLastError();
  const cudaError_t completed = cudaStreamSynchronize(stream);
  return result == cudaSuccess ? completed : result;
}

extern "C" void cugeo_raster_geolocation_inverse_layout(size_t *v) {
  const size_t values[] = {
    sizeof(GeolocationField), alignof(GeolocationField), offsetof(GeolocationField, data),
    offsetof(GeolocationField, row_stride), offsetof(GeolocationField, column_stride),
    offsetof(GeolocationField, dtype), offsetof(GeolocationField, reserved),
    sizeof(GeolocationGrid), alignof(GeolocationGrid), offsetof(GeolocationGrid, x),
    offsetof(GeolocationGrid, y), offsetof(GeolocationGrid, node_width), offsetof(GeolocationGrid, node_height),
    offsetof(GeolocationGrid, source_width), offsetof(GeolocationGrid, source_height),
    offsetof(GeolocationGrid, offsets), offsetof(GeolocationGrid, steps), offsetof(GeolocationGrid, x_nodata),
    offsetof(GeolocationGrid, center), offsetof(GeolocationGrid, separable), offsetof(GeolocationGrid, has_x_nodata),
    offsetof(GeolocationGrid, reserved), sizeof(GeolocationWorkerReport), alignof(GeolocationWorkerReport),
    offsetof(GeolocationWorkerReport, exhausted), offsetof(GeolocationWorkerReport, peak_slots),
    sizeof(GeolocationResources), alignof(GeolocationResources), offsetof(GeolocationResources, local_bytes_per_thread),
    offsetof(GeolocationResources, registers), offsetof(GeolocationResources, block_threads),
    offsetof(GeolocationResources, multiprocessors), offsetof(GeolocationResources, active_blocks_per_multiprocessor),
    sizeof(GeolocationDetail), alignof(GeolocationDetail), offsetof(GeolocationDetail, reason), offsetof(GeolocationDetail, classification), alignof(BoundsSlot)};
  for (size_t i = 0; i < sizeof(values) / sizeof(*values); ++i) v[i] = values[i];
}

#include "geolocation_planning.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
namespace {
using PlanningExtrema = geolocation_planning::Extrema;
using PlanningReduction = cub::BlockReduce<PlanningExtrema, 128>;

__global__ void geolocation_planning_extrema(GeolocationGrid grid,
    PlanningExtrema *partials, const GeolocationPlanningInfo *info, bool edges) {
  __shared__ PlanningReduction::TempStorage reduction;
  auto extrema = geolocation_planning::empty_extrema();
  const size_t count = edges ? (grid.node_width + 1 + grid.node_height + 1) *
                                  (grid.center ? 2 : 1)
                            : grid.node_width * grid.node_height;
  for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       k < count; k += size_t(gridDim.x) * blockDim.x) {
    geolocation_planning::Pair p;
    uint64_t order;
    bool valid;
    if (!edges) {
      size_t i = k % grid.node_width, j = k / grid.node_width;
      p = geolocation_planning::node(grid, i, j);
      valid = !geolocation_planning::marked(grid, p);
      order = geolocation_planning::node_order(i, j, grid.node_width, grid.node_height);
    } else {
      const size_t nx = grid.node_width + 1, ny = grid.node_height + 1;
      double u, v;
      if (!grid.center) {
        u = k < nx ? double(k) : double(grid.node_width);
        v = k < nx ? double(grid.node_height) : double(k-nx);
      } else if (k < 2*nx) {
        u = double(k % nx); v = k < nx ? -.5 : double(grid.node_height)-.5;
      } else {
        u = k-2*nx < ny ? -.5 : double(grid.node_width)-.5;
        v = double((k-2*nx) % ny);
      }
      valid = geolocation_planning::forward_lattice(grid, u, v, info->geographic, p);
      if (valid && info->geographic) p.x = fmin(fmax(p.x, -180.), 180.);
      order = grid.node_width * grid.node_height + k;
    }
    if (valid) geolocation_planning::extend(extrema, p, order);
  }
  auto result = PlanningReduction(reduction).Reduce(extrema, geolocation_planning::MergeExtrema{});
  if (!threadIdx.x) partials[blockIdx.x] = result;
}

__global__ void geolocation_planning_reduce(const PlanningExtrema *partials,
    size_t count, GeolocationPlanningInfo *info, uint32_t geographic, bool edges,
    size_t node_count) {
  __shared__ PlanningReduction::TempStorage reduction;
  auto extrema = geolocation_planning::empty_extrema();
  for (size_t i = threadIdx.x; i < count; i += blockDim.x)
    extrema = geolocation_planning::MergeExtrema{}(extrema, partials[i]);
  extrema = PlanningReduction(reduction).Reduce(extrema, geolocation_planning::MergeExtrema{});
  if (threadIdx.x) return;
  if (edges) {
    auto previous = geolocation_planning::empty_extrema();
    for (int k = 0; k < 4; ++k) {
      previous.points[k] = {info->extrema[k][0], info->extrema[k][1]};
      previous.order[k] = 0;
    }
    extrema = geolocation_planning::MergeExtrema{}(previous, extrema);
  }
  for (int k = 0; k < 4; ++k) {
    info->extrema[k][0] = extrema.points[k].x;
    info->extrema[k][1] = extrema.points[k].y;
  }
  if (!edges) {
    info->geographic = geographic && extrema.points[0].x >= -180 && extrema.points[1].x <= 180;
    info->reason = geolocation_numeric::None;
    return;
  }
  double pixel = sqrt((extrema.points[1].x-extrema.points[0].x) *
                      (extrema.points[3].y-extrema.points[2].y) / (double(node_count)*1.3));
  const double min_x = extrema.points[0].x - pixel/2, max_x = extrema.points[1].x + pixel/2;
  const double min_y = extrema.points[2].y - pixel/2, max_y = extrema.points[3].y + pixel/2;
  double width = ceil((max_x-min_x)/pixel), height = ceil((max_y-min_y)/pixel);
  if (!(pixel > 0 && isfinite(pixel) && width > 0 && width+2 < INT_MAX &&
        height > 0 && height+2 < INT_MAX)) {
    info->reason = geolocation_numeric::NonFinite;
    return;
  }
  info->width = size_t(width)+1; info->height = size_t(height)+1;
  const double transform[6] = {min_x, (max_x-min_x)/width, 0., max_y, 0., -(max_y-min_y)/height};
  for (int i = 0; i < 6; ++i) info->transform[i] = transform[i];
}

__global__ void geolocation_planning_forward_map(GeolocationGrid grid,
    const GeolocationPlanningInfo *info, double *x, double *y, uint8_t *status, uint32_t *reasons,size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(blockDim.x) * gridDim.x) {
    geolocation_planning::Pair result;
    uint32_t reason=geolocation_numeric::None;
    bool valid = geolocation_planning::forward(grid, {x[i], y[i]}, info->geographic, result,&reason);
    status[i] = valid ? 0 : reason ? 3 : 1;
    reasons[i]=reason;
    x[i] = valid ? result.x : HUGE_VAL; y[i] = valid ? result.y : HUGE_VAL;
  }
}
}

extern "C" int cugeo_raster_geolocation_planning_layout(
    const GeolocationGrid *grid, size_t *blocks, size_t *bytes) {
  cudaDeviceProp properties{}; int device;
  auto code = cudaGetDevice(&device);
  if (code == cudaSuccess) code = cudaGetDeviceProperties(&properties, device);
  if (code != cudaSuccess) return code;
  if (!grid || !blocks || !bytes || !grid->node_width || !grid->node_height ||
      grid->node_width > SIZE_MAX / grid->node_height ||
      grid->node_width > SIZE_MAX-2 || grid->node_height > SIZE_MAX-2-grid->node_width)
    return cudaErrorInvalidValue;
  size_t count = grid->node_width * grid->node_height;
  size_t sum = grid->node_width + grid->node_height + 2;
  if (sum > SIZE_MAX / (grid->center ? 2 : 1)) return cudaErrorInvalidValue;
  size_t edges = sum * (grid->center ? 2 : 1), work=std::max(count,edges);
  *blocks = std::min(std::max(size_t(1), (work-1)/128+1),
                     size_t(properties.multiProcessorCount)*4);
  *bytes = *blocks * sizeof(PlanningExtrema);
  return cudaSuccess;
}

extern "C" int cugeo_raster_geolocation_planning_metadata(
    const GeolocationGrid *grid, GeolocationPlanningInfo *info, void *scratch,
    size_t blocks, uint32_t geographic, uintptr_t stream_value) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_value);
  auto partials = static_cast<PlanningExtrema *>(scratch);
  geolocation_planning_extrema<<<static_cast<unsigned>(blocks),128,0,stream>>>(*grid, partials, info, false);
  auto code = cudaPeekAtLastError();
  if (code != cudaSuccess) return code;
  geolocation_planning_reduce<<<1,128,0,stream>>>(partials, blocks, info, geographic, false,
                                                grid->node_width*grid->node_height);
  code = cudaPeekAtLastError();
  if (code != cudaSuccess) return code;
  geolocation_planning_extrema<<<static_cast<unsigned>(blocks),128,0,stream>>>(*grid, partials, info, true);
  code = cudaPeekAtLastError();
  if (code != cudaSuccess) return code;
  geolocation_planning_reduce<<<1,128,0,stream>>>(partials, blocks, info, geographic, true,
                                                grid->node_width*grid->node_height);
  return cudaPeekAtLastError();
}

extern "C" int cugeo_raster_geolocation_planning_forward(
    const GeolocationGrid *grid, const GeolocationPlanningInfo *info,
    double *x, double *y, uint8_t *status, uint32_t *reasons,size_t count, uintptr_t stream) {
  size_t blocks = std::min(size_t(1024), std::max(size_t(1), (count+127)/128));
  geolocation_planning_forward_map<<<static_cast<unsigned>(blocks),128,0,
      reinterpret_cast<cudaStream_t>(stream)>>>(*grid, info, x, y, status, reasons,count);
  return cudaPeekAtLastError();
}

namespace {
struct SeedScratch {
  geolocation_planning::Sample *samples;
  uint64_t *keys[2], *values[2];
  void *sort;
  size_t bytes, sort_bytes;
  cudaError_t result;
  SeedScratch(void *data, size_t count) {
    auto base=static_cast<char *>(data);
    samples=reinterpret_cast<geolocation_planning::Sample *>(base);
    size_t at=count*sizeof(*samples);
    for(int k=0;k<2;++k) {
      keys[k]=reinterpret_cast<uint64_t *>(base ? base+at : nullptr); at+=4*count*sizeof(uint64_t);
      values[k]=reinterpret_cast<uint64_t *>(base ? base+at : nullptr); at+=4*count*sizeof(uint64_t);
    }
    sort=base ? base+at : nullptr; sort_bytes=0;
    result=cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,keys[0],keys[1],values[0],values[1],int(4*count));
    bytes=sort_bytes<=SIZE_MAX-at ? at+sort_bytes : 0;
  }
};

__global__ void geolocation_planning_scatter(GeolocationGrid grid,
    const GeolocationPlanningInfo *info,const double *axes,const GeolocationLatticeSpan *spans,
    size_t span_count,size_t first,size_t count,geolocation_planning::Sample *samples,
    uint64_t *keys,uint64_t *values) {
  for(size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;k<count;k+=size_t(gridDim.x)*blockDim.x) {
    size_t index=first+k,lo=0,hi=span_count;
    while(hi-lo>1) { size_t mid=lo+(hi-lo)/2; if(spans[mid].first>index) hi=mid; else lo=mid; }
    const auto span=spans[lo]; index-=span.first;
    geolocation_planning::Sample s{};
    bool valid=geolocation_planning::sample(grid,*info,axes[span.x+index%span.width],
                                           axes[span.y+index/span.width],s);
    samples[k]=s;
    int64_t ix=valid ? int64_t(floor(s.px)) : -2,iy=valid ? int64_t(floor(s.py)) : -2;
    for(int corner=0;corner<4;++corner) {
      int64_t x=ix+(corner&1),y=iy+(corner>>1);
      keys[4*k+corner]=x>=0 && y>=0 && x<int64_t(info->width) && y<int64_t(info->height) ?
                          uint64_t(y)*info->width+uint64_t(x) : UINT64_MAX;
      values[4*k+corner]=k;
    }
  }
}

__global__ void geolocation_planning_seed_map(GeolocationGrid grid,
    const GeolocationPlanningInfo *info,geolocation_planning::Seed *seeds,float *weights,
    const geolocation_planning::Sample *samples,const uint64_t *keys,const uint64_t *values,
    size_t records,size_t workers,double *workspace,GeolocationWorkerReport *reports) {
  size_t worker=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(worker>=workers) return;
  if(reports[worker].exhausted) return;
  geolocation_inverse::Arena arena{workspace+worker*geolocation_inverse::slot_count*geolocation_inverse::slot_terms};
  for(size_t i=worker;i<records && !arena.exhausted;i+=workers) {
    uint64_t key=keys[i];
    if(key==UINT64_MAX || (i && keys[i-1]==key)) continue;
    geolocation_planning::Accumulator a{seeds[key].x,seeds[key].y,weights[key],seeds[key].reason};
    size_t end=i+1;
    while(end<records && keys[end]==key) ++end;
    for(size_t j=i;j<end && !arena.exhausted;++j)
      geolocation_planning::accumulate(arena,grid,*info,samples[values[j]],key%info->width,key/info->width,a);
    if(arena.exhausted) a.reason=geolocation_numeric::Capacity;
    seeds[key]={a.x,a.y,a.reason}; weights[key]=a.weight;
  }
  reports[worker]={uint32_t(arena.exhausted),max(reports[worker].peak_slots,arena.peak)};
}

__global__ void geolocation_planning_finish_seeds(geolocation_planning::Seed *seeds,float *weights,size_t count,bool initialize) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x) {
    if(initialize) { seeds[i]={0,0,0}; weights[i]=0; }
    else if(seeds[i].reason || !(weights[i]>0)) seeds[i]=geolocation_planning::missing(seeds[i].reason);
    else { seeds[i].x/=weights[i]; seeds[i].y/=weights[i]; }
  }
}

__global__ void geolocation_planning_inverse_map(GeolocationGrid grid,
    const GeolocationPlanningInfo *info, const geolocation_planning::Seed *raw,
    double *x,double *y,uint8_t *status,uint32_t *reasons,size_t count,size_t workers,double *workspace,
    GeolocationWorkerReport *reports) {
  size_t worker=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(worker>=workers) return;
  geolocation_inverse::Arena arena{workspace+worker*geolocation_inverse::slot_count*geolocation_inverse::slot_terms};
  geolocation_planning::Seeds seeds{arena,grid,*info,raw};
  for(size_t i=worker;i<count;) {
    arena.reason=geolocation_numeric::None;
    geolocation_planning::Pair result;
    int match=geolocation_planning::inverse(seeds,{x[i],y[i]},result);
    if(arena.exhausted) match=-1;
    status[i]=match>0?0:match==0?1:3;
    reasons[i]=arena.reason;
    x[i]=match>0?result.x:HUGE_VAL; y[i]=match>0?result.y:HUGE_VAL;
    if(count-i<=workers) break;
    i+=workers;
  }
  reports[worker]={uint32_t(arena.exhausted),arena.peak};
}
}

extern "C" int cugeo_raster_geolocation_planning_axis(size_t count,double *values,
    size_t *offsets,size_t *lengths,size_t *capacity) {
  if(!count || !capacity) return cudaErrorInvalidValue;
  const size_t blocks=(count-1)/1024+1;
  auto visit=[&](bool write,size_t &size) {
    geolocation_planning::RangeCursor cursor(count);
    size=0;
    for(size_t block=0;block<blocks;++block) {
      auto range=cursor.next();
      size_t first=size;
      for(double value=range.first;value<range.end;value+=geolocation_planning::lattice_step) {
        if(size==SIZE_MAX) return false;
        if(write) values[size]=value;
        ++size;
      }
      if(write) { offsets[block]=first; lengths[block]=size-first; }
    }
    return true;
  };
  size_t size;
  if(!visit(false,size)) return cudaErrorMemoryAllocation;
  if(values) {
    if(!offsets || !lengths || *capacity<size) return cudaErrorInvalidValue;
    if(!visit(true,size)) return cudaErrorMemoryAllocation;
  }
  *capacity=size;
  return cudaSuccess;
}

extern "C" int cugeo_raster_geolocation_planning_seed_bytes(size_t samples,size_t *bytes) {
  if(!samples || samples>size_t(INT_MAX)/4) return cudaErrorInvalidValue;
  SeedScratch layout(nullptr,samples); *bytes=layout.bytes;
  return layout.bytes ? layout.result : cudaErrorMemoryAllocation;
}
extern "C" int cugeo_raster_geolocation_planning_seeds(
    const GeolocationGrid *grid,const GeolocationPlanningInfo *info,void *seeds,float *weights,size_t count,
    const double *axes,const GeolocationLatticeSpan *spans,size_t span_count,
    size_t first,size_t samples,void *scratch,size_t scratch_bytes,
    size_t workers,void *workspace,GeolocationWorkerReport *reports,size_t *submitted,uintptr_t stream_value) {
  for(int k=0;k<3;++k) submitted[k]=0;
  if(!workers || !count || !samples || samples>size_t(INT_MAX)/4) return cudaErrorInvalidValue;
  SeedScratch layout(scratch,samples);
  if(layout.result!=cudaSuccess) return layout.result;
  if(!layout.bytes || scratch_bytes<layout.bytes) return cudaErrorInvalidValue;
  auto stream=reinterpret_cast<cudaStream_t>(stream_value);
  auto blocks=static_cast<unsigned>(std::min(size_t(1024),(samples+127)/128));
  geolocation_planning_scatter<<<blocks,128,0,stream>>>(*grid,info,axes,spans,span_count,first,samples,
      layout.samples,layout.keys[0],layout.values[0]);
  auto code=cudaGetLastError(); if(code!=cudaSuccess) return code;
  submitted[0]=1; submitted[1]=1;
  code=cub::DeviceRadixSort::SortPairs(layout.sort,layout.sort_bytes,layout.keys[0],layout.keys[1],
                                      layout.values[0],layout.values[1],int(4*samples),0,64,stream);
  if(code!=cudaSuccess) {
    auto pending=cudaGetLastError();
    return pending!=cudaSuccess && pending!=code ? pending : code;
  }
  geolocation_planning_seed_map<<<static_cast<unsigned>((workers+31)/32),32,0,stream>>>(*grid,info,
      static_cast<geolocation_planning::Seed *>(seeds),weights,layout.samples,layout.keys[1],layout.values[1],
      4*samples,workers,static_cast<double *>(workspace),reports);
  code=cudaGetLastError();
  if(code==cudaSuccess) submitted[2]=1;
  return code;
}
extern "C" int cugeo_raster_geolocation_planning_seed_finish(void *seeds,float *weights,size_t count,bool initialize,uintptr_t stream) {
  auto blocks=static_cast<unsigned>(std::min(size_t(1024),(count+127)/128));
  geolocation_planning_finish_seeds<<<blocks,128,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<geolocation_planning::Seed *>(seeds),weights,count,initialize);
  return cudaGetLastError();
}
extern "C" int cugeo_raster_geolocation_planning_preload(size_t workers,size_t *launches,uintptr_t stream_value) {
  if(!workers || workers/32+(workers%32!=0)>UINT32_MAX) return cudaErrorInvalidValue;
  auto stream=reinterpret_cast<cudaStream_t>(stream_value);
  auto blocks=static_cast<unsigned>(workers/32+(workers%32!=0));
  geolocation_planning_seed_map<<<blocks,32,0,stream>>>(GeolocationGrid{},nullptr,nullptr,nullptr,
      nullptr,nullptr,nullptr,0,0,nullptr,nullptr);
  auto first=cudaGetLastError();
  *launches=first==cudaSuccess ? 1 : 0;
  geolocation_planning_inverse_map<<<blocks,32,0,stream>>>(GeolocationGrid{},nullptr,nullptr,
      nullptr,nullptr,nullptr,nullptr,0,0,nullptr,nullptr);
  auto second=cudaGetLastError();
  if(second==cudaSuccess) ++*launches;
  auto completed=cudaStreamSynchronize(stream);
  return first!=cudaSuccess ? first : second!=cudaSuccess ? second : completed;
}

extern "C" int cugeo_raster_geolocation_planning_inverse(
    const GeolocationGrid *grid,const GeolocationPlanningInfo *info,const void *seeds,
    double *x,double *y,uint8_t *status,uint32_t *reasons,size_t count,size_t workers,void *workspace,
    GeolocationWorkerReport *reports,uintptr_t stream) {
  if(!workers) return cudaErrorInvalidValue;
  geolocation_planning_inverse_map<<<static_cast<unsigned>((workers+31)/32),32,0,
    reinterpret_cast<cudaStream_t>(stream)>>>(*grid,info,
    static_cast<const geolocation_planning::Seed *>(seeds),x,y,status,reasons,count,workers,
    static_cast<double *>(workspace),reports);
  return cudaPeekAtLastError();
}

extern "C" void cugeo_raster_geolocation_planning_wire_layout(size_t *values) {
  const size_t result[] = {sizeof(GeolocationPlanningInfo),alignof(GeolocationPlanningInfo),
    offsetof(GeolocationPlanningInfo,extrema),offsetof(GeolocationPlanningInfo,transform),
    offsetof(GeolocationPlanningInfo,width),offsetof(GeolocationPlanningInfo,height),
    offsetof(GeolocationPlanningInfo,geographic),offsetof(GeolocationPlanningInfo,reason),
    sizeof(geolocation_planning::Seed),sizeof(geolocation_planning::Extrema),
    sizeof(GeolocationLatticeSpan),alignof(GeolocationLatticeSpan),offsetof(GeolocationLatticeSpan,first),
    offsetof(GeolocationLatticeSpan,width),offsetof(GeolocationLatticeSpan,height),
    offsetof(GeolocationLatticeSpan,x),offsetof(GeolocationLatticeSpan,y)};
  for(size_t i=0;i<sizeof(result)/sizeof(*result);++i) values[i]=result[i];
}

extern "C" int cugeo_raster_geolocation_planning_resources(GeolocationResources *seeds,GeolocationResources *inverse) {
  auto code=geolocation_resources(geolocation_planning_seed_map,seeds);
  return code==cudaSuccess ? geolocation_resources(geolocation_planning_inverse_map,inverse) : code;
}
