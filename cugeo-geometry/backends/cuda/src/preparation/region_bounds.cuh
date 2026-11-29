// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../geometry/point_region.cuh"
#include "../geometry/profile_bounds.cuh"
#include "../geometry/zones_view.h"
#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace cugeo_geometry_cuda::preparation {
// fminf/fmaxf over finite, directed-rounded fp32 vertex envelopes is exact,
// associative and commutative (-0 orders below +0); the empty box is the identity.
struct MergeBounds {
    __device__ geometry::Box operator()(geometry::Box a,geometry::Box b) const {
        return geometry::merge(a,b);
    }
};
inline geometry::Box host_empty_box() { return {INFINITY,INFINITY,-INFINITY,-INFINITY}; }

namespace region_bounds_detail {
constexpr unsigned kWarp=32;
constexpr unsigned kBlock=128;
constexpr unsigned kLargeBlock=256;
// A lane alone merges a segment of at most kLaneLength elements, the warp a
// segment of at most kWarpLength (at most 64 strided steps per lane), and
// blocks each longer segment.
constexpr uint64_t kLaneLength=kWarp;
constexpr uint64_t kWarpLength=uint64_t(kWarp)*64;
// Elements of one warp's short segments staged in shared memory per round.
constexpr unsigned kStage=256;

struct Segment { uint64_t begin,end; };
// Every part is one contiguous vertex segment (all of its rings); a part
// without rings is empty.
struct PartVertices {
    geometry::RegionView z;
    __device__ uint64_t items() const { return z.parts; }
    __device__ Segment segment(uint64_t part) const {
        return {z.ring_coordinates[z.part_rings[part]],z.ring_coordinates[z.part_rings[part+1]]};
    }
    // Outward fp32 envelope of one vertex; geometry::point_box owns the
    // conservative-rounding contract.
    __device__ geometry::Box element(uint64_t vertex) const {
        return geometry::point_box(geometry::xy(z,vertex,0),geometry::xy(z,vertex,1));
    }
};
// A present row spans its consecutive parts; an absent row is empty.
struct RowParts {
    geometry::RegionView z;
    const geometry::Box* parts;
    __device__ uint64_t items() const { return z.rows; }
    __device__ Segment segment(uint64_t row) const {
        if (z.states[row]!=2) return {0,0};
        return {z.row_parts[row],z.row_parts[row+1]};
    }
    __device__ geometry::Box element(uint64_t part) const { return parts[part]; }
};
// A present row spans its parts' vertices, for a caller that keeps no part
// boxes; an absent row is empty.
struct RowVertices {
    geometry::RegionView z;
    __device__ uint64_t items() const { return z.rows; }
    __device__ Segment segment(uint64_t row) const {
        if (z.states[row]!=2) return {0,0};
        return {z.ring_coordinates[z.part_rings[z.row_parts[row]]],z.ring_coordinates[z.part_rings[z.row_parts[row+1]]]};
    }
    __device__ geometry::Box element(uint64_t vertex) const { return PartVertices{z}.element(vertex); }
};

// The segments too long for a warp, listed by segment_bounds in slots of its
// counter: each slot's item, a partial box in order-preserving words merged
// by the slot's tiles, and how many of its tiles have merged.
struct LongList {
    uint64_t* items;
    uint4* partial;
    unsigned* done;
    unsigned long long* count;
};
// Maps a float to a word whose unsigned order is the float order of fminf and
// fmaxf (-0 below +0), so word atomics merge partial boxes exactly.
__device__ inline unsigned ordered(float f) {
    const unsigned u=__float_as_uint(f);
    return u&0x80000000u ? ~u : u|0x80000000u;
}
__device__ inline float unordered(unsigned w) {
    return __uint_as_float(w&0x80000000u ? w&0x7fffffffu : ~w);
}

__device__ inline uint64_t warp_min(uint64_t v) {
    for (unsigned d=kWarp/2;d;d/=2) { const auto o=__shfl_xor_sync(~0u,v,d); v=o<v ? o : v; }
    return v;
}
__device__ inline uint64_t warp_max(uint64_t v) {
    for (unsigned d=kWarp/2;d;d/=2) { const auto o=__shfl_xor_sync(~0u,v,d); v=o>v ? o : v; }
    return v;
}

// Each warp takes 32 consecutive items per step, a lane per item. A lane
// merges its own short segment; the full warp merges each medium segment in
// turn; a long segment is listed in `list`, with its item, an empty partial
// box and a zero tile count, for long_segment_bounds.
// When every segment of the step is short and together they span at most
// 32 short segments' elements, the warp first stages the span's elements in
// shared memory with coalesced reads, so each lane's merge reads no scattered
// global memory. Every step bound is warp-uniform, so every lane reaches each
// collective.
template<class Source>
__global__ void __launch_bounds__(kBlock) segment_bounds(Source s,geometry::Box* out,
                                                        LongList list) {
    using WarpReduce=cub::WarpReduce<geometry::Box>;
    __shared__ typename WarpReduce::TempStorage storage[kBlock/kWarp];
    __shared__ geometry::Box staged[kBlock/kWarp][kStage];
    const unsigned lane=threadIdx.x%kWarp,warp=threadIdx.x/kWarp;
    const uint64_t items=s.items(),stride=uint64_t(gridDim.x)*kBlock;
    for (uint64_t base=uint64_t(blockIdx.x)*kBlock+uint64_t(warp)*kWarp;base<items;base+=stride) {
        const uint64_t item=base+lane;
        Segment g{0,0};
        if (item<items) g=s.segment(item);
        const uint64_t length=g.end-g.begin;
        const bool lane_owned=item<items && length<=kLaneLength;
        const uint64_t low=warp_min(length ? g.begin : UINT64_MAX),high=warp_max(length ? g.end : 0);
        if (__all_sync(~0u,item>=items || length<=kLaneLength) && (high<=low || high-low<=kWarp*kLaneLength)) {
            auto b=geometry::empty_box();
            for (uint64_t chunk=low;chunk<high;chunk+=kStage) {
                const uint64_t n=high-chunk<kStage ? high-chunk : kStage;
                for (unsigned k=lane;k<n;k+=kWarp) staged[warp][k]=s.element(chunk+k);
                __syncwarp();
                const auto first=g.begin>chunk ? g.begin : chunk,last=g.end<chunk+n ? g.end : chunk+n;
                for (auto i=first;i<last;++i) b=geometry::merge(b,staged[warp][i-chunk]);
                __syncwarp();
            }
            if (lane_owned) out[item]=b;
            continue;
        }
        if (lane_owned) {
            auto b=geometry::empty_box();
            for (auto i=g.begin;i<g.end;++i) b=geometry::merge(b,s.element(i));
            out[item]=b;
        }
        if (length>kWarpLength) {
            const auto slot=atomicAdd(list.count,1ull);
            const auto empty=geometry::empty_box();
            list.items[slot]=item;
            list.partial[slot]=make_uint4(ordered(empty.xmin),ordered(empty.ymin),ordered(empty.xmax),ordered(empty.ymax));
            list.done[slot]=0;
        }
        for (unsigned medium=__ballot_sync(~0u,length>kLaneLength && length<=kWarpLength);medium;medium&=medium-1) {
            const int owner=__ffs(medium)-1;
            const uint64_t begin=__shfl_sync(~0u,g.begin,owner),end=__shfl_sync(~0u,g.end,owner);
            auto b=geometry::empty_box();
            for (auto i=begin+lane;i<end;i+=kWarp) b=geometry::merge(b,s.element(i));
            b=WarpReduce(storage[warp]).Reduce(b,MergeBounds{});
            if (!lane) out[base+owner]=b;
        }
    }
}

// The listed long segments, split into `tiles` equal tiles each so that the
// grid has at least one tile per block (one tile each once the list holds as
// many segments as the grid has blocks), claimed by a grid stride over the
// count segment_bounds published earlier in stream order. A segment of one
// tile is written by its block; the tiles of a split segment merge into its
// slot's partial box, and the last of them to finish writes the box.
template<class Source>
__global__ void __launch_bounds__(kLargeBlock) long_segment_bounds(Source s,geometry::Box* out,LongList list) {
    using BlockReduce=cub::BlockReduce<geometry::Box,kLargeBlock>;
    __shared__ typename BlockReduce::TempStorage storage;
    const uint64_t count=*list.count;
    if (!count) return;
    const uint64_t tiles=count>=gridDim.x ? 1 : (gridDim.x+count-1)/count;
    for (uint64_t unit=blockIdx.x;unit<count*tiles;unit+=gridDim.x) {
        const uint64_t slot=unit/tiles,tile=unit%tiles;
        const auto item=list.items[slot];
        const auto g=s.segment(item);
        const uint64_t share=(g.end-g.begin+tiles-1)/tiles;
        const uint64_t begin=g.begin+tile*share<g.end ? g.begin+tile*share : g.end;
        const uint64_t end=g.end-begin<share ? g.end : begin+share;
        auto b=geometry::empty_box();
        for (auto i=begin+threadIdx.x;i<end;i+=kLargeBlock) b=geometry::merge(b,s.element(i));
        b=BlockReduce(storage).Reduce(b,MergeBounds{});
        if (!threadIdx.x) {
            if (tiles==1) {
                out[item]=b;
            } else {
                auto& p=list.partial[slot];
                atomicMin(&p.x,ordered(b.xmin)); atomicMin(&p.y,ordered(b.ymin));
                atomicMax(&p.z,ordered(b.xmax)); atomicMax(&p.w,ordered(b.ymax));
                // Release this tile's merges before its count; the tile that
                // counts last acquires every other tile's merges.
                __threadfence();
                if (atomicAdd(&list.done[slot],1u)==tiles-1) {
                    __threadfence();
                    const volatile uint4& v=p;
                    out[item]={unordered(v.x),unordered(v.y),unordered(v.z),unordered(v.w)};
                }
            }
        }
        __syncthreads();
    }
}

inline size_t align(size_t bytes,size_t to) { return (bytes+to-1)/to*to; }
// Every segment the list receives is longer than kWarpLength and the
// segments of one launch are disjoint: parts and rows over vertices span
// vertices, rows over part boxes span parts. So the list never holds more
// than this many items.
inline uint64_t long_capacity(const geometry::RegionView& z,bool part_bounds_kept) {
    const auto vertices=z.vertices/(kWarpLength+1),parts=z.parts/(kWarpLength+1);
    return part_bounds_kept && parts>vertices ? parts : vertices;
}
struct Layout { size_t partial,items,done,bytes; };
inline Layout layout(const geometry::RegionView& z,bool part_bounds_kept) {
    Layout l{};
    const auto capacity=long_capacity(z,part_bounds_kept);
    l.partial=align(2*sizeof(unsigned long long),alignof(uint4));
    l.items=l.partial+capacity*sizeof(uint4);
    l.done=l.items+capacity*sizeof(uint64_t);
    l.bytes=l.done+capacity*sizeof(unsigned);
    return l;
}
template<class Kernel>
cudaError_t grid(Kernel kernel,unsigned threads,uint64_t wanted,unsigned limit,unsigned& blocks) {
    int device=0,multiprocessors=0,per_multiprocessor=0;
    if (const auto status=cudaGetDevice(&device)) return status;
    if (const auto status=cudaDeviceGetAttribute(&multiprocessors,cudaDevAttrMultiProcessorCount,device)) return status;
    if (const auto status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor,kernel,int(threads),0))
        return status;
    uint64_t resident=uint64_t(multiprocessors)*uint64_t(per_multiprocessor>0 ? per_multiprocessor : 1);
    if (limit && limit<resident) resident=limit;
    blocks=unsigned(wanted<resident ? wanted : resident);
    return cudaSuccess;
}
template<class Source,class Launched>
cudaError_t run(const Source& s,uint64_t items,uint64_t capacity,geometry::Box* out,LongList list,
                unsigned limit,cudaStream_t stream,Launched& launched) {
    if (!items) return cudaSuccess;
    unsigned blocks=0;
    if (const auto status=grid(segment_bounds<Source>,kBlock,(items+kBlock-1)/kBlock,limit,blocks)) return status;
    segment_bounds<<<blocks,kBlock,0,stream>>>(s,out,list);
    launched();
    if (!capacity) return cudaSuccess;
    if (const auto status=grid(long_segment_bounds<Source>,kLargeBlock,capacity,limit,blocks)) return status;
    long_segment_bounds<<<blocks,kLargeBlock,0,stream>>>(s,out,list);
    launched();
    return cudaSuccess;
}
}

// Scratch bytes of region_bounds: two list counters and the list of segments
// too long for one warp, with each slot's partial box and tile count.
inline size_t region_bounds_scratch_bytes(const geometry::RegionView& z,bool part_bounds_kept) {
    if (!z.rows && !z.parts) return 0;
    return region_bounds_detail::layout(z,part_bounds_kept).bytes;
}

// Calls visit(kernel) for each kernel region_bounds can launch, so a caller can
// audit their attributes, such as local memory, before any launch.
template<class Visit>
void region_bounds_kernels(Visit visit) {
    using namespace region_bounds_detail;
    visit(segment_bounds<PartVertices>); visit(segment_bounds<RowParts>); visit(segment_bounds<RowVertices>);
    visit(long_segment_bounds<PartVertices>); visit(long_segment_bounds<RowParts>);
    visit(long_segment_bounds<RowVertices>);
}

// Variable-offset cub::DeviceSegmentedReduce uses a block per segment;
// its small-segment policies require the size hint from the fixed-size overload.
// Sharing part/row work avoids reading every vertex twice.
// Offsets must be validated. Scratch has region_bounds_scratch_bytes bytes
// and must outlive all work on stream; this function does not synchronize.
// Empty/absent rows and ringless parts publish empty outward-fp32 boxes.
// Row boxes equal a vertex reduction bitwise, with or without part_bounds.
// grid_limit 0 imposes no caller cap.
template<class Launched>
cudaError_t region_bounds(void* scratch,const geometry::RegionView& z,geometry::Box* row_bounds,
                          geometry::Box* part_bounds,cudaStream_t stream,Launched launched,unsigned grid_limit=0) {
    using namespace region_bounds_detail;
    if (!z.rows && !z.parts) return cudaSuccess;
    const auto l=layout(z,part_bounds!=nullptr);
    auto* bytes=static_cast<unsigned char*>(scratch);
    auto* counts=reinterpret_cast<unsigned long long*>(bytes);
    LongList list{reinterpret_cast<uint64_t*>(bytes+l.items),reinterpret_cast<uint4*>(bytes+l.partial),
                  reinterpret_cast<unsigned*>(bytes+l.done),counts};
    if (const auto status=cudaMemsetAsync(counts,0,2*sizeof(unsigned long long),stream)) return status;
    if (!part_bounds)
        return run(RowVertices{z},z.rows,z.vertices/(kWarpLength+1),row_bounds,list,grid_limit,stream,launched);
    if (const auto status=run(PartVertices{z},z.parts,z.vertices/(kWarpLength+1),part_bounds,list,
                              grid_limit,stream,launched)) return status;
    list.count=counts+1;
    return run(RowParts{z,part_bounds},z.rows,z.parts/(kWarpLength+1),row_bounds,list,
               grid_limit,stream,launched);
}

static __global__ void singleton_group(geometry::ZonesView z,uint64_t* codes,int64_t* keys,uint8_t* valid) {
    if (!blockIdx.x && !threadIdx.x) {
        const auto present=z.id_valid[0];
        codes[0]=0; valid[0]=present;
        // NULL payloads may be uninitialized and must never be read.
        keys[0]=present ? z.ids[0] : 0;
    }
}
}
