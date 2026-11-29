// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the device passes of the prepared Region pair cursor (left rows of
// one prepared index against the BVH of another, or of the same one):
// topology derivation, BVH candidate count/fill, batch planning, exact
// Intersects refinement in stages (a small batch's undecided pairs each
// split over many warps), warp-per-pair ST_DWithin refinement, ordered
// compaction, and page emission.
// Does not own: cursor state, memory admission or paging policy
// (providers/region_pair_cursor.cpp), refinement by relation
// (region_pair_relate.cu), or the exact predicates
// (geometry/region_region*.cuh, geometry/region_relate*.cuh,
// geometry/distance.cuh).
#include "region_pair_cursor.h"
#include "region_pair_device.cuh"
#include "region_pair_reach.cuh"
#include "srid_labels.h"

#include "../geometry/box_gap.cuh"
#include "../geometry/distance.cuh"
#include "../geometry/region_region.cuh"
#include "../geometry/region_region_ordered.cuh"
#include "../geometry/region_region_warp.cuh"
#include "../geometry/region_relate_lone.cuh"
#include "../geometry/region_relate_warp.cuh"
#include "../geometry/region_row_measure.cuh"
#include "../geometry/tree_bounds.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_find.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>

namespace {
using LabelRange=cugeo_geometry_cuda_srid_bounds;
using MergeLabels=cugeo_geometry_cuda::srid_labels::Merge;
struct ReverseLabels {
    const LabelRange* labels;uint64_t rows;
    __device__ LabelRange operator()(uint64_t i) const { return labels[rows-1-i]; }
};
__device__ bool label_present(const cugeo_geometry_cuda_prepared_view& view,uint64_t row,uint32_t operation) {
    return view.regions.id_valid[row] && view.regions.states[row]!=CUGEO_GEOMETRY_CUDA_NULL &&
        (operation!=CUGEO_GEOMETRY_CUDA_COVERS || view.regions.states[row]==CUGEO_GEOMETRY_CUDA_NONEMPTY);
}
__global__ void label_keys(cugeo_geometry_cuda_prepared_view right,uint32_t operation,
                            int64_t* keys,LabelRange* labels) {
    const auto& r=right.regions;
    for (uint64_t b=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;b<r.rows;
         b+=uint64_t(gridDim.x)*blockDim.x) {
        keys[b]=r.id_valid[b] ? r.ids[b] : 0;
        labels[b]={};
        if (label_present(right,b,operation)) {
            const auto srid=r.row_srid ? r.row_srid[b] : r.identity.srid;
            const auto key=uint32_t(srid)^0x80000000u;
            labels[b]={key,key,b,b};
        }
    }
}
__global__ void label_guard(cugeo_geometry_cuda_prepared_view left,cugeo_geometry_cuda_prepared_view right,
                             uint64_t first,uint64_t count,uint32_t operation,
                             const int64_t* keys,const LabelRange* suffix,
                             cugeo_geometry_cuda_region_label_control* control) {
    const auto& l=left.regions;const auto rows=right.regions.rows;
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;
         i+=uint64_t(gridDim.x)*blockDim.x) {
        const auto a=first+i;
        if (!label_present(left,a,operation)) continue;
        const auto after=uint64_t(cuda::std::upper_bound(keys,keys+rows,l.ids[a])-keys);
        if (after==rows) continue;
        const auto range=suffix[rows-after-1];
        if (range.min_row==UINT64_MAX) continue;
        atomicExch(&control->present,1u);
        const auto ls=l.row_srid ? l.row_srid[a] : l.identity.srid;
        const auto low=int32_t(range.min_key^0x80000000u);
        const auto high=int32_t(range.max_key^0x80000000u);
        const auto rs=ls!=low ? low : high;
        if (ls!=rs && atomicCAS(&control->mixed,0u,1u)==0) {
            control->left=ls;control->right=rs;
            control->left_row=a;control->right_row=ls!=low ? range.min_row : range.max_row;
        }
    }
}
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_label_guard(const cugeo_geometry_cuda_prepared_view* left,
    const cugeo_geometry_cuda_prepared_view* right,uint64_t first,uint64_t count,uint32_t operation,
    cugeo_geometry_cuda_region_label_control* control,void* scratch,size_t* scratch_bytes,
    cugeo_geometry_cuda_region_pair_work* work,void* stream) {
    const auto s=static_cast<cudaStream_t>(stream);
    const auto rows=right->regions.rows;
    constexpr size_t row_bytes=2*sizeof(int64_t)+3*sizeof(LabelRange);
    if (!scratch_bytes || rows>INT64_MAX || rows>SIZE_MAX/row_bytes ||
        (rows && count>UINT64_MAX/rows)) return kRegionLabelOverflow;
    if (!count || !rows) {
        if (!scratch) { *scratch_bytes=0;return 0; }
        return control ? int(cudaMemsetAsync(control,0,sizeof(*control),s)) : int(cudaErrorInvalidValue);
    }
    size_t sort_bytes=0,scan_bytes=0;
    auto* no_keys=static_cast<int64_t*>(nullptr);
    auto* no_labels=static_cast<LabelRange*>(nullptr);
    const auto reverse=cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                      ReverseLabels{no_labels,rows});
    auto status=cudaSuccess;
    if (rows && count) {
        status=cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,no_keys,no_keys,
            no_labels,no_labels,int64_t(rows),0,64,s);
        if (!status) status=cub::DeviceScan::InclusiveScan(nullptr,scan_bytes,reverse,
            no_labels,MergeLabels{},int64_t(rows),s);
    }
    if (status) return int(status);
    const auto temp=std::max(sort_bytes,scan_bytes);
    const auto arrays=rows*row_bytes;
    if (arrays>SIZE_MAX-255) return kRegionLabelOverflow;
    const auto fixed=(arrays+255)/256*256;
    if (temp>SIZE_MAX-fixed) return kRegionLabelOverflow;
    const auto needed=fixed+temp;
    if (!scratch) { *scratch_bytes=needed;return 0; }
    if (*scratch_bytes<needed || !control || !work) return int(cudaErrorInvalidValue);
    status=cudaMemsetAsync(control,0,sizeof(*control),s);
    if (status || !rows || !count) return int(status);
    auto* keys=static_cast<int64_t*>(scratch);auto* sorted=keys+rows;
    auto* labels=reinterpret_cast<LabelRange*>(sorted+rows);auto* ordered=labels+rows;
    auto* suffix=ordered+rows;void* buffer=static_cast<uint8_t*>(scratch)+fixed;
    unsigned key_grid=0,key_threads=0,guard_grid=0,guard_threads=0;
    if (const auto failed=cugeo_geometry_cuda::region_pair::resident_grid(label_keys,rows,key_grid,key_threads))
        return failed;
    if (const auto failed=cugeo_geometry_cuda::region_pair::resident_grid(label_guard,count,guard_grid,guard_threads))
        return failed;
    label_keys<<<key_grid,key_threads,0,s>>>(*right,operation,keys,labels);
    if (auto failed=cugeo_geometry_cuda::region_pair::launched(work)) return int(failed);
    status=cub::DeviceRadixSort::SortPairs(buffer,sort_bytes,keys,sorted,labels,ordered,
        int64_t(rows),0,64,s);
    if (auto failed=cugeo_geometry_cuda::region_pair::primitive(work,status)) return int(failed);
    const auto reversed=cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0},
                                                       ReverseLabels{ordered,rows});
    status=cub::DeviceScan::InclusiveScan(buffer,scan_bytes,reversed,suffix,MergeLabels{},
        int64_t(rows),s);
    if (auto failed=cugeo_geometry_cuda::region_pair::primitive(work,status)) return int(failed);
    label_guard<<<guard_grid,guard_threads,0,s>>>(*left,*right,first,count,operation,sorted,suffix,control);
    return int(cugeo_geometry_cuda::region_pair::launched(work));
}


namespace {

using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::region_region::OrientationSupport;
using cugeo_geometry_cuda::geometry::region_relate_rays::owner;
namespace warp = cugeo_geometry_cuda::geometry::region_region_warp;
namespace ordered = cugeo_geometry_cuda::geometry::region_region_ordered;
namespace relate = cugeo_geometry_cuda::geometry::region_relate_warp;

constexpr unsigned kThreads = 128;
constexpr unsigned kRefineThreads = 256;

unsigned blocks(uint64_t items, unsigned threads = kThreads) {
    return cugeo_geometry_cuda::region_pair::grid_blocks(items, threads);
}

using cugeo_geometry_cuda::region_pair::device_topology;
using cugeo_geometry_cuda::region_pair::publish_error;
using cugeo_geometry_cuda::region_pair::source_row;
using namespace cugeo_geometry_cuda::region_pair;

__device__ __forceinline__ void add(uint64_t* target, uint64_t value) {
    if (value) atomicAdd(reinterpret_cast<unsigned long long*>(target), value);
}

__global__ void block_boxes(cugeo_geometry_cuda::geometry::RegionView regions, Box* boxes, uint64_t count, const cugeo_geometry_cuda_cpp_gather_counts* extents, const uint32_t* fault) {
    regions = cugeo_geometry_cuda::region_pair::live_regions(regions, extents, fault);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        auto box = cugeo_geometry_cuda::geometry::empty_box();
        const auto begin = i * warp::kBlock;
        const auto end = min(begin + warp::kBlock + 1, regions.vertices);
        for (auto v = begin; v < end; ++v)
            box = cugeo_geometry_cuda::geometry::merge(
                box, cugeo_geometry_cuda::geometry::point_box(xy(regions, v, 0), xy(regions, v, 1)));
        boxes[i] = box;
    }
}

// Box k of `supers` is the union of boxes [32k, 32k + 32) of `blocks`
// (superblocks from blocks, hyperblocks from superblocks).
__global__ void superblock_boxes(const Box* blocks, uint64_t block_count, Box* supers,
                                 uint64_t count) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        auto box = cugeo_geometry_cuda::geometry::empty_box();
        for (uint64_t k = i * 32; k < min(i * 32 + 32, block_count); ++k)
            box = cugeo_geometry_cuda::geometry::merge(box, blocks[k]);
        supers[i] = box;
    }
}

__global__ void ring_starts(cugeo_geometry_cuda::geometry::RegionView regions, uint32_t* bits, const cugeo_geometry_cuda_cpp_gather_counts* extents, const uint32_t* fault) {
    regions = cugeo_geometry_cuda::region_pair::live_regions(regions, extents, fault);
    for (uint64_t ring = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; ring < regions.rings;
         ring += uint64_t(gridDim.x) * blockDim.x) {
        const auto v = regions.ring_coordinates[ring];
        if (v < regions.vertices) atomicOr(bits + (v >> 5), 1u << (v & 31));
    }
}

// The outward fp32 box of each row's bounds. One lane per row: a row with
// no hole has every vertex in its bounds and takes its prepared box; the
// warp then reads the shells of the holed rows of its 32 rows one at a time.
__global__ void shell_boxes(cugeo_geometry_cuda::geometry::RegionView regions, const Box* bounds,
                            Box* shells, const cugeo_geometry_cuda_cpp_gather_counts* extents, const uint32_t* fault) {
    regions = cugeo_geometry_cuda::region_pair::live_regions(regions, extents, fault);
    const unsigned lane = threadIdx.x & 31;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t base = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) & ~uint64_t(31);
         base < regions.rows; base += stride) {
        const uint64_t mine = base + lane;
        const bool present = mine < regions.rows;
        const bool holed = present && !cugeo_geometry_cuda::geometry::unholed(regions, mine);
        if (present && !holed) shells[mine] = bounds[mine];
        for (auto mask = __ballot_sync(0xffffffffu, holed); mask; mask &= mask - 1) {
            const uint64_t row = base + __ffs(mask) - 1;
            const auto b = cugeo_geometry_cuda::geometry::warp_row_bounds(regions, row, lane);
            if (lane == 0)
                shells[row] =
                    b.min_x <= b.max_x
                        ? cugeo_geometry_cuda::geometry::merge(cugeo_geometry_cuda::geometry::point_box(b.min_x, b.min_y),
                                                 cugeo_geometry_cuda::geometry::point_box(b.max_x, b.max_y))
                        : cugeo_geometry_cuda::geometry::empty_box();
        }
    }
}

// A row is in band when every coordinate is prunable. in_band starts as all
// ones; one thread per vertex clears the byte of its row (found by binary
// search, only for the rare vertex out of band).
__global__ void rows_in_band(cugeo_geometry_cuda::geometry::RegionView regions, uint8_t* in_band, const cugeo_geometry_cuda_cpp_gather_counts* extents, const uint32_t* fault) {
    regions = cugeo_geometry_cuda::region_pair::live_regions(regions, extents, fault);
    const uint64_t vertices = regions.rings ? regions.ring_coordinates[regions.rings] : 0;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < vertices;
         v += uint64_t(gridDim.x) * blockDim.x) {
        if (cugeo_geometry_cuda::geometry::region_region::prunable_coordinate(xy(regions, v, 0)) &&
            cugeo_geometry_cuda::geometry::region_region::prunable_coordinate(xy(regions, v, 1)))
            continue;
        const auto ring = owner(regions.ring_coordinates, 0, regions.rings, v);
        const auto part = owner(regions.part_rings, 0, regions.parts, ring);
        in_band[owner(regions.row_parts, 0, regions.rows, part)] = 0;
    }
}

// A ring's lowest vertex is its least by y, then x, then index. Only rows in
// band (rows_in_band) have their ring sides read, and their coordinates are
// finite, so the order is total and any reduction tree finds the same vertex.
struct Lowest {
    double y, x;
    uint64_t v;
};

__device__ __forceinline__ Lowest vertex_at(const cugeo_geometry_cuda::geometry::RegionView& regions,
                                            uint64_t v) {
    return {xy(regions, v, 1), xy(regions, v, 0), v};
}

struct Lower {
    __device__ __forceinline__ Lowest operator()(const Lowest& a, const Lowest& b) const {
        return b.y < a.y || (b.y == a.y && (b.x < a.x || (b.x == a.x && b.v < a.v))) ? b : a;
    }
};

// Lower over vertex indices, reading their coordinates.
struct LowerIndex {
    const cugeo_geometry_cuda::geometry::RegionView& regions;
    __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const {
        return Lower{}(vertex_at(regions, a), vertex_at(regions, b)).v;
    }
};

// A ring of more than kChunk vertices is long. Vertex k belongs to chunk
// k / kChunk; chunk_lowest reduces each chunk whose first vertex lies in a
// long ring, over the chunk's vertices in that ring, and ring_sides folds a
// long ring's vertices before its first chunk start with those chunks, so
// every vertex of the ring is read once. Both kernels share kChunk and the
// test n > kChunk.
constexpr uint64_t kChunk = 4096;
constexpr unsigned kChunkThreads = 256;

uint64_t chunk_count(const cugeo_geometry_cuda::geometry::RegionView& regions) {
    return (regions.vertices + kChunk - 1) / kChunk;
}

// One block per chunk whose first vertex lies in a long ring of an areal
// row: the lowest of the chunk's vertices in that ring.
__global__ void __launch_bounds__(kChunkThreads)
    chunk_lowest(cugeo_geometry_cuda::geometry::RegionView regions, uint64_t* lowest, uint64_t chunks, const cugeo_geometry_cuda_cpp_gather_counts* extents, const uint32_t* fault) {
    regions = cugeo_geometry_cuda::region_pair::live_regions(regions, extents, fault);
    chunks = min(chunks, (regions.vertices + kChunk - 1) / kChunk);
    using Reduce = cub::BlockReduce<Lowest, kChunkThreads>;
    __shared__ typename Reduce::TempStorage storage;
    for (uint64_t chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
        const uint64_t first = chunk * kChunk;
        const auto ring = owner(regions.ring_coordinates, 0, regions.rings, first);
        const auto begin = regions.ring_coordinates[ring];
        const auto end = regions.ring_coordinates[ring + 1];
        if (end <= first || end - begin <= kChunk) continue;
        const auto part = owner(regions.part_rings, 0, regions.parts, ring);
        const auto row = owner(regions.row_parts, 0, regions.rows, part);
        if (!cugeo_geometry_cuda::geometry::region_region::is_areal(regions.families[row])) continue;
        const auto last = min(first + kChunk, end);
        auto best = vertex_at(regions, first);
        for (uint64_t v = first + threadIdx.x; v < last; v += kChunkThreads)
            best = Lower{}(best, vertex_at(regions, v));
        best = Reduce(storage).Reduce(best, Lower{});
        if (threadIdx.x == 0) lowest[chunk] = best.v;
        __syncthreads();
    }
}

// One warp per ring of an areal row: its interior side from the turn at its
// lowest vertex, which is convex, between the nearest distinct neighbours; a
// hole's interior side is the polygon's exterior. A long ring reads the
// vertices before its first chunk and the lowest vertex of each of its
// chunks (`chunks`, from chunk_lowest). Unless the rows are declared VALID
// (`valid`), a hole's byte also carries relate::kUncheckedHole. Rings of
// other rows are skipped.
__global__ void __launch_bounds__(kThreads)
    ring_sides(cugeo_geometry_cuda::geometry::RegionView regions, bool valid, const uint64_t* chunks,
               uint8_t* sides, const cugeo_geometry_cuda_cpp_gather_counts* extents, const uint32_t* fault) {
    regions = cugeo_geometry_cuda::region_pair::live_regions(regions, extents, fault);
    using Reduce = cub::WarpReduce<uint64_t>;
    __shared__ typename Reduce::TempStorage storage[kThreads / 32];
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t ring = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         ring < regions.rings; ring += warps) {
        const auto part = owner(regions.part_rings, 0, regions.parts, ring);
        const auto row = owner(regions.row_parts, 0, regions.rows, part);
        if (!cugeo_geometry_cuda::geometry::region_region::is_areal(regions.families[row])) continue;
        const bool hole = ring != regions.part_rings[part];
        const uint8_t unchecked = hole && !valid ? relate::kUncheckedHole : 0;
        const auto begin = regions.ring_coordinates[ring];
        const auto end = regions.ring_coordinates[ring + 1];
        if (begin >= end) {
            if (lane == 0) sides[ring] = relate::kInteriorLeft | unchecked;
            continue;
        }
        const uint64_t n = end - begin;
        auto lowest = vertex_at(regions, begin);
        if (n > kChunk) {
            const uint64_t head = (begin + kChunk - 1) / kChunk * kChunk;
            for (uint64_t v = begin + lane; v < head; v += 32)
                lowest = Lower{}(lowest, vertex_at(regions, v));
            for (uint64_t c = head / kChunk + lane; c * kChunk < end; c += 32)
                lowest = Lower{}(lowest, vertex_at(regions, chunks[c]));
        } else {
#pragma unroll 4
            for (uint64_t v = begin + lane; v < end; v += 32) {
                const double y = xy(regions, v, 1), x = xy(regions, v, 0);
                if (y < lowest.y || (y == lowest.y && x < lowest.x)) lowest = {y, x, v};
            }
        }
        const auto best = Reduce(storage[threadIdx.x >> 5]).Reduce(lowest.v, LowerIndex{regions});
        if (lane != 0) continue;
        lowest = vertex_at(regions, best);
        auto side = relate::kInteriorLeft;  // degenerate rings: either side
        if (n >= 3) {
            const double mx = lowest.x, my = lowest.y;
            auto distinct = [&](uint64_t v) {
                return xy(regions, v, 0) != mx || xy(regions, v, 1) != my;
            };
            uint64_t previous = lowest.v, next = lowest.v;
            for (uint64_t step = 0; step < n; ++step) {
                previous = previous == begin ? end - 1 : previous - 1;
                if (distinct(previous)) break;
            }
            for (uint64_t step = 0; step < n; ++step) {
                next = next + 1 == end ? begin : next + 1;
                if (distinct(next)) break;
            }
            const auto turn = cugeo_geometry_cuda::geometry::region_region::orient(
                xy(regions, previous, 0), xy(regions, previous, 1), mx, my,
                xy(regions, next, 0), xy(regions, next, 1));
            if (turn.support != OrientationSupport::supported)
                side = relate::kRingSideUnknown;
            else if (turn.sign != 0)
                side = (turn.sign > 0) != hole ? relate::kInteriorLeft : relate::kInteriorRight;
        }
        sides[ring] = side | unchecked;
    }
}

// One warp per vertex block: the lone bits of its segments, one pass of
// region_relate_lone::derive. Four resident blocks per SM (128 registers)
// hide more of its load latency than the two that ptxas's own budget (178
// registers) allows.
template <bool Retry>
__global__ void __launch_bounds__(kThreads, 4) lone_segments(cugeo_geometry_cuda::geometry::RegionView regions, warp::Topology topology,
                              const uint8_t* in_band, uint32_t* bits, uint8_t* stopped,
                              uint64_t count, const cugeo_geometry_cuda_cpp_gather_counts* extents, const uint32_t* fault) {
    regions = cugeo_geometry_cuda::region_pair::live_regions(regions, extents, fault);
    count = min(count, (regions.vertices + warp::kBlock - 1) / warp::kBlock);
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    for (uint64_t block = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; block < count;
         block += warps)
        cugeo_geometry_cuda::geometry::region_relate_lone::derive<Retry>(regions, topology, in_band, block,
                                                           lane, bits, stopped);
}

// One warp walks the BVH for one left row; lane i owns the subtree rooted at
// node 2^d + i, d = min(5, log2(leaves)). Skipping the overlap tests above
// depth d only admits nodes that the subtrees then test themselves. Under
// ST_DWithin (`DWithin`), `box` is the left row's reach_box against every row
// of the index, whose root box bounds their magnitude; outside it the walk
// tests nodes against the left box itself and carries no second box.
template <bool DWithin>
struct Walk {
    uint64_t node, root;
    Box box;
};
template <>
struct Walk<false> {
    uint64_t node, root;
};

template <bool DWithin>
__device__ __forceinline__ Walk<DWithin> start_walk(const cugeo_geometry_cuda_prepared_view& view,
                                                    Box left_box, const Reach& reach,
                                                    unsigned lane) {
    unsigned depth = 0;
    while (depth < 5 && (uint64_t{2} << depth) <= view.tree_leaves) ++depth;
    const uint64_t fanout = uint64_t{1} << depth;
    const uint64_t root = lane < fanout ? fanout + lane : 0;
    if constexpr (DWithin) {
        if (!root) return {0, 0, {}};
        const double magnitude = cugeo_geometry_cuda::distance::box_magnitude(cugeo_geometry_cuda::distance::bounds_of(
            cugeo_geometry_cuda::geometry::tree_box(static_cast<const Box*>(view.tree),
                                      static_cast<const Box*>(view.bounds), view.order,
                                      view.tree_leaves, 1)));
        return {root, root, reach_box(left_box, reach, magnitude)};
    } else {
        return {root, root};
    }
}

// The successor of `node` in a preorder confined to the subtree at `root`.
__device__ __forceinline__ uint64_t next_within(uint64_t node, uint64_t root) {
    while (node != root && (node & 1)) node >>= 1;
    return node == root ? 0 : node + 1;
}

// Advances the walk over `view` (the right index) to the next right row that
// may relate to `left` (its box is within `reach` of the left box) and passes
// the key relation (`keyed`: strictly above `left_key`); UINT64_MAX once the
// subtree is exhausted. `DWithin` is whether `reach` is ST_DWithin's.
template <bool DWithin>
__device__ uint64_t next_right(const cugeo_geometry_cuda_prepared_view& view, const Box* shells, Box left_box,
                               Box left_shell, bool keyed, int64_t left_key, const Reach& reach,
                               Walk<DWithin>& walk, Telemetry& telemetry) {
    const auto* tree = static_cast<const Box*>(view.tree);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    while (walk.node) {
        const auto node = walk.node;
        ++telemetry.visits;
        if (node < view.tree_leaves) {
            bool enter;
            if constexpr (DWithin)
                enter = node_reaches(walk.box, tree[node], reach);
            else
                enter = cugeo_geometry_cuda::geometry::overlaps(left_box, tree[node]);
            walk.node = enter ? node * 2 : next_within(node, walk.root);
            continue;
        }
        const auto right = view.order[node - view.tree_leaves];
        walk.node = next_within(node, walk.root);
        if (right == UINT64_MAX) continue;
        bool reached;
        if constexpr (DWithin)
            reached = within_reach(left_box, bounds[right], reach.radius);
        else
            reached = cugeo_geometry_cuda::geometry::overlaps(left_box, bounds[right]);
        if (!reached ||
            !admits(view, shells, left_box, left_shell, keyed, left_key, reach, right, telemetry))
            continue;
        return right;
    }
    return UINT64_MAX;
}

// One warp per left row.
template <bool DWithin>
__global__ void __launch_bounds__(kThreads)
    count(cugeo_geometry_cuda_prepared_view left_view, const Box* left_shells, cugeo_geometry_cuda_prepared_view right_view,
          const Box* right_shells, bool keyed, Reach reach, uint64_t first, uint64_t rows,
          uint64_t* counts) {
    using Reduce = cub::WarpReduce<uint64_t>;
    __shared__ typename Reduce::TempStorage storage[kThreads / 32];
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const auto* bounds = static_cast<const Box*>(left_view.bounds);
    for (uint64_t i = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; i < rows;
         i += warps) {
        const auto left = first + i;
        uint64_t n = 0;
        if (active_left(left_view, left, keyed)) {
            Telemetry ignored;
            auto walk = start_walk<DWithin>(right_view, bounds[left], reach, lane);
            while (next_right(right_view, right_shells, bounds[left],
                              left_shells ? left_shells[left] : bounds[left], keyed,
                              left_key(left_view, left, keyed), reach, walk,
                              ignored) != UINT64_MAX)
                ++n;
        }
        n = Reduce(storage[threadIdx.x >> 5]).Sum(n);
        if (lane == 0) counts[i] = n;
    }
}

// One warp per left row. Each round, every lane with a candidate writes it
// at its rank among those lanes, so the candidate order is deterministic.
template <bool DWithin>
__global__ void fill(cugeo_geometry_cuda_prepared_view left_view, const Box* left_shells,
                     cugeo_geometry_cuda_prepared_view right_view, const Box* right_shells, bool keyed,
                     Reach reach, uint64_t first, uint64_t begin, uint64_t end,
                     const uint64_t* offsets,
                     cugeo_geometry_cuda_region_pair_candidate* candidates,
                     cugeo_geometry_cuda_region_pair_control* control) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const auto* bounds = static_cast<const Box*>(left_view.bounds);
    const auto base = offsets[begin];
    Telemetry telemetry;
    uint64_t skipped = 0;
    for (uint64_t i = begin + ((uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
         i < end; i += warps) {
        const auto left = first + i;
        if (!active_left(left_view, left, keyed)) {
            skipped += lane == 0;
            continue;
        }
        const auto left_box = bounds[left];
        const auto left_shell = left_shells ? left_shells[left] : left_box;
        const auto key = left_key(left_view, left, keyed);
        auto walk = start_walk<DWithin>(right_view, left_box, reach, lane);
        auto at = offsets[i] - base;
        for (;;) {
            const auto right =
                next_right(right_view, right_shells, left_box, left_shell, keyed, key, reach,
                           walk, telemetry);
            const auto found = __ballot_sync(warp::kFullMask, right != UINT64_MAX);
            if (!found) break;
            if (right != UINT64_MAX)
                candidates[at + __popc(found & ((1u << lane) - 1))] = {left, right};
            at += __popc(found);
        }
    }
    add(&control->tree_node_visits, telemetry.visits);
    add(&control->bbox_candidates, telemetry.candidates);
    add(&control->null_key_rejections, telemetry.null_keys);
    add(&control->key_order_rejections, telemetry.key_order);
    add(&control->skipped_left_rows, skipped);
}

__global__ void plan(const uint64_t* offsets, uint64_t count, uint64_t begin, uint64_t budget,
                     cugeo_geometry_cuda_region_pair_control* control) {
    // Largest end in (begin, count] with offsets[end] - offsets[begin] <= budget.
    const auto base = offsets[begin];
    uint64_t low = begin + 1, high = count;
    while (low < high) {
        const auto middle = low + (high - low + 1) / 2;
        if (offsets[middle] - base <= budget) low = middle;
        else high = middle - 1;
    }
    control->batch_end = low;
    control->batch_candidates = offsets[low] - base;
}

__global__ void record_total(const uint64_t* offsets, uint64_t count,
                             cugeo_geometry_cuda_region_pair_control* control) {
    control->total_candidates = offsets[count];
}

// One stage of Intersects over the candidates (region_region_warp::Stage):
// whole alone (`staged` false), or head then rest (`staged` true, the stage
// in `run`). Whole: one warp per candidate. Head: one warp per in-band
// candidate. Rest: each in-band pair the head left undecided on warps / count
// warps, at least one, so that the few pairs of a small batch spread over the
// device; each warp runs one slice, and a pair's slices stop once its flag is
// set. A pair with an out-of-band coordinate takes the sequential
// classifier's unpruned order on one whole warp, so that its answer and its
// numeric refusal are that classifier's; its one owner is its warp in whole
// and slice 0 of rest in a staged batch, beside the in-band slices.
// `flags` is zero on entry to the first stage and only goes from zero to one:
// whole stores its pair's answer as the flag's only writer, and head and rest
// store only a one, so a pair's slices need no order among them. In-band
// slices cannot refuse (every coordinate lies in the band where `orient`
// never declines), so a pair's refusal comes from its one classifier owner.
// Two blocks per SM set a 128-register target; without it the staged body's
// stack grows.
template <bool staged>
__global__ void __launch_bounds__(kRefineThreads, 2)
    refine(warp::Stage run, cugeo_geometry_cuda_prepared_view left_view, warp::Topology left_topology,
           const uint8_t* left_in_band, const Box* left_shells, cugeo_geometry_cuda_prepared_view right_view,
           warp::Topology right_topology, const uint8_t* right_in_band, const Box* right_shells,
           const cugeo_geometry_cuda_region_pair_candidate* candidates, uint64_t count, uint8_t* flags,
           cugeo_geometry_cuda_region_pair_control* control, const uint64_t* active,
           const cugeo_geometry_cuda_cpp_gather_counts* left_extents, const cugeo_geometry_cuda_cpp_gather_counts* right_extents, uint64_t resident) {
    count = cugeo_geometry_cuda::region_pair::live_count(count, active);
    // Another warp can publish a refusal while this warp enters the collective.
    const unsigned refused = active ? __shfl_sync(0xffffffffu,
        (threadIdx.x & 31) ? 0u : atomicAdd(&control->error, 0u), 0) : 0u;
    if (refused || !count ||
        (active && (staged ? count * 32 >= resident : count * 32 < resident))) return;
    left_view.regions = cugeo_geometry_cuda::region_pair::live_regions(left_view.regions, left_extents);
    right_view.regions = cugeo_geometry_cuda::region_pair::live_regions(right_view.regions, right_extents);
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const warp::Side left_side{left_view.regions, left_topology,
                               static_cast<const Box*>(left_view.bounds)};
    const warp::Side right_side{right_view.regions, right_topology,
                                static_cast<const Box*>(right_view.bounds)};
    const warp::Stage stage = staged ? run : warp::Stage::whole;
    const uint64_t slices = stage != warp::Stage::rest || warps < count ? 1 : warps / count;
    for (uint64_t w = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         w < count * slices; w += warps) {
        const uint64_t c = stage == warp::Stage::rest ? w % count : w;
        const uint64_t slice = stage == warp::Stage::rest ? w / count : 0;
        const auto pair = candidates[c];
        if (!cugeo_geometry_cuda::region_pair::shells_admit(CUGEO_GEOMETRY_CUDA_INTERSECTS, left_shells[pair.left],
                                              right_shells[pair.right]))
            continue;
        const bool in_band = left_in_band[pair.left] && right_in_band[pair.right];
        if (stage == warp::Stage::head && !in_band) continue;
        if (stage == warp::Stage::rest &&
            (in_band ? warp::decided({0, 1, flags + c}, lane) : slice != 0))
            continue;
        const warp::Slice share{slice, slices, slices > 1 ? flags + c : nullptr};
        bool hit = false;
        auto support = OrientationSupport::supported;
        if (in_band)
            hit = warp::intersects(left_side, pair.left, right_side, pair.right, lane, support,
                                   stage, share);
        else
            hit = ordered::intersects(left_side, pair.left, right_side, pair.right, lane,
                                      support);
        if (lane == 0) {
            if (support != OrientationSupport::supported)
                publish_error(control, left_view, right_view, pair.left, pair.right);
            else if (stage == warp::Stage::whole)
                flags[c] = hit;  // the only writer of its pair's flag in its launch
            else if (hit)
                warp::set_flag(flags + c);
        }
    }
}

// One warp per candidate: ST_DWithin as the pair's distance accumulator
// (contracts/distance-pairs.md) in SQL argument order (distance::rows,
// stopping once it reaches the radius).
__global__ void __launch_bounds__(kRefineThreads)
    refine_within(cugeo_geometry_cuda_prepared_view left_view, cugeo_geometry_cuda_prepared_view right_view,
                  bool right_first, double radius,
                  const cugeo_geometry_cuda_region_pair_candidate* candidates, uint64_t count,
                  uint8_t* flags) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const cugeo_geometry_cuda::distance::Side left{{}, left_view.regions, true};
    const cugeo_geometry_cuda::distance::Side right{{}, right_view.regions, true};
    const auto goal = cugeo_geometry_cuda::distance::dwithin_goal(radius);
    for (uint64_t c = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; c < count;
         c += warps) {
        const auto pair = candidates[c];
        const double best =
            right_first ? cugeo_geometry_cuda::distance::rows(right, pair.right, left, pair.left, goal, lane)
                        : cugeo_geometry_cuda::distance::rows(left, pair.left, right, pair.right, goal, lane);
        if (lane == 0) flags[c] = radius >= best;
    }
}

// One warp per left row: the lanes walk the right BVH as fill does, and the
// warp refines the candidates of each round in lane order, as refine's whole
// stage does, until the row's first match. A row without one keeps its first
// refused pair, as source rows, in `refusals` when given.
__global__ void __launch_bounds__(kRefineThreads, 2)
    first_match(cugeo_geometry_cuda_prepared_view left_view, warp::Topology left_topology,
                const uint8_t* left_in_band, const Box* left_shells,
                cugeo_geometry_cuda_prepared_view right_view, warp::Topology right_topology,
                const uint8_t* right_in_band, const Box* right_shells, uint64_t first,
                uint64_t begin, uint64_t end, cugeo_geometry_cuda_region_pair_candidate* rows,
                uint8_t* flags, cugeo_geometry_cuda_region_pair_candidate* refusals, uint8_t* refused_flags,
                cugeo_geometry_cuda_region_pair_control* control) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const auto* bounds = static_cast<const Box*>(left_view.bounds);
    const warp::Side left_side{left_view.regions, left_topology, bounds};
    const warp::Side right_side{right_view.regions, right_topology,
                                static_cast<const Box*>(right_view.bounds)};
    const Reach reach{kAnyOverlap, false, 0.};
    Telemetry telemetry;
    uint64_t refined = 0, skipped = 0, refused_count = 0;
    for (uint64_t i = begin + ((uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
         i < end; i += warps) {
        const auto left = first + i;
        uint64_t witness = UINT64_MAX, refused = UINT64_MAX;
        if (active_left(left_view, left, false)) {
            const auto left_box = bounds[left];
            const auto left_shell = left_shells[left];
            auto walk = start_walk<false>(right_view, left_box, reach, lane);
            while (witness == UINT64_MAX) {
                const auto right = next_right(right_view, right_shells, left_box, left_shell,
                                              false, 0, reach, walk, telemetry);
                auto found = __ballot_sync(warp::kFullMask, right != UINT64_MAX);
                if (!found) break;
                for (; found && witness == UINT64_MAX; found &= found - 1) {
                    const auto candidate = __shfl_sync(warp::kFullMask, right, __ffs(found) - 1);
                    if (!shells_admit(CUGEO_GEOMETRY_CUDA_INTERSECTS, left_shell, right_shells[candidate]))
                        continue;
                    refined += lane == 0;
                    auto support = OrientationSupport::supported;
                    const bool hit =
                        left_in_band[left] && right_in_band[candidate]
                            ? warp::intersects(left_side, left, right_side, candidate, lane,
                                               support, warp::Stage::whole)
                            : ordered::intersects(left_side, left, right_side, candidate, lane,
                                                  support);
                    if (support != OrientationSupport::supported) {
                        if (refused == UINT64_MAX) refused = candidate;
                    } else if (hit) {
                        witness = candidate;
                    }
                }
            }
        } else {
            skipped += lane == 0;
        }
        if (lane == 0) {
            const bool refused_row = witness == UINT64_MAX && refused != UINT64_MAX;
            refused_count += refused_row;
            rows[i - begin] = {left, witness};
            flags[i - begin] = witness != UINT64_MAX;
            if (refusals) {
                refusals[i - begin] = {source_row(left_view, left),
                                       refused_row ? source_row(right_view, refused) : 0};
                refused_flags[i - begin] = refused_row;
            }
        }
    }
    add(&control->tree_node_visits, telemetry.visits);
    add(&control->bbox_candidates, telemetry.candidates);
    add(&control->refined, refined);
    add(&control->refused, refused_count);
    add(&control->skipped_left_rows, skipped);
}

__global__ void emit(cugeo_geometry_cuda_prepared_view left_view, cugeo_geometry_cuda_prepared_view right_view,
                     const cugeo_geometry_cuda_region_pair_candidate* matches, uint64_t from, uint64_t count,
                     uint64_t* left_rows, uint64_t* right_rows, uint64_t at) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto pair = matches[from + i];
        left_rows[at + i] = source_row(left_view, pair.left);
        right_rows[at + i] = source_row(right_view, pair.right);
    }
}

// A row whose state is not NULL (EMPTY included).
struct Present {
    __device__ bool operator()(uint8_t state) const { return state != CUGEO_GEOMETRY_CUDA_NULL; }
};

// Maps FindIf's position in a scan of `items` rows starting at index-local
// row `first` to that row, and FindIf's `items`, no such row, to UINT64_MAX.
struct LocalRow {
    uint64_t items;
    uint64_t first;
    __device__ uint64_t operator()(uint64_t position) const {
        return position == items ? UINT64_MAX : first + position;
    }
};

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_region_pair_first_present(const cugeo_geometry_cuda_prepared_view* left,
                                                   uint64_t first, uint64_t count,
                                                   const cugeo_geometry_cuda_prepared_view* right,
                                                   uint64_t* found, void* scratch,
                                                   size_t* scratch_bytes,
                                                   cugeo_geometry_cuda_region_pair_work* work, void* stream) {
    if (!left || !right || !scratch_bytes || first > left->regions.rows ||
        count > left->regions.rows - first)
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto search = [&](const uint8_t* states, uint64_t items, uint64_t offset,
                            uint64_t* out, size_t& bytes) {
        return cub::DeviceFind::FindIf(scratch, bytes, states,
                                       cuda::make_transform_output_iterator(
                                           out, LocalRow{items, offset}),
                                       Present{}, items, cuda_stream);
    };
    const auto rows = right->regions.rows;
    if (!scratch) {
        size_t left_bytes = 0, right_bytes = 0;
        auto status = search(left->regions.states, count, first, found, left_bytes);
        if (status != cudaSuccess) return int(status);
        status = search(right->regions.states, rows, 0, found, right_bytes);
        *scratch_bytes = std::max<size_t>({left_bytes, right_bytes, 1});
        return int(status);
    }
    if (!found || !work) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const struct {
        const uint8_t* states;
        uint64_t items;
        uint64_t offset;
    } sides[2]{{left->regions.states + first, count, first}, {right->regions.states, rows, 0}};
    for (int i = 0; i < 2; ++i) {
        const auto& side = sides[i];
        auto bytes = *scratch_bytes;
        // FindIf over no rows launches an empty grid, which the runtime rejects.
        const auto status =
            side.items ? primitive(work, search(side.states, side.items, side.offset, found + i,
                                                bytes))
                       : cudaMemsetAsync(found + i, 0xff, sizeof(uint64_t), cuda_stream);
        if (status != cudaSuccess) return int(status);
    }
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_ready() {
    cudaFuncAttributes attributes{};
    for (const void* kernel :
         {reinterpret_cast<const void*>(label_keys), reinterpret_cast<const void*>(label_guard), reinterpret_cast<const void*>(block_boxes), reinterpret_cast<const void*>(ring_starts),
          reinterpret_cast<const void*>(superblock_boxes),
          reinterpret_cast<const void*>(rows_in_band), reinterpret_cast<const void*>(shell_boxes),
          reinterpret_cast<const void*>(count<true>),
          reinterpret_cast<const void*>(count<false>),
          reinterpret_cast<const void*>(fill<true>), reinterpret_cast<const void*>(fill<false>),
          reinterpret_cast<const void*>(plan),
          reinterpret_cast<const void*>(record_total),
          reinterpret_cast<const void*>(refine<true>),
          reinterpret_cast<const void*>(refine<false>),
          reinterpret_cast<const void*>(refine_within),
          reinterpret_cast<const void*>(first_match),
          reinterpret_cast<const void*>(chunk_lowest), reinterpret_cast<const void*>(ring_sides),
          reinterpret_cast<const void*>(lone_segments<false>),
          reinterpret_cast<const void*>(lone_segments<true>),
          reinterpret_cast<const void*>(emit)}) {
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess) return int(status);
    }
    return cugeo_geometry_cuda_cpp_region_pair_relate_ready();
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_block_count(const cugeo_geometry_cuda_prepared_view* view) {
    return view ? (view->regions.vertices + warp::kBlock - 1) / warp::kBlock : 0;
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_superblock_count(const cugeo_geometry_cuda_prepared_view* view) {
    return (cugeo_geometry_cuda_cpp_region_pair_block_count(view) + 31) / 32;
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_hyperblock_count(const cugeo_geometry_cuda_prepared_view* view) {
    return (cugeo_geometry_cuda_cpp_region_pair_superblock_count(view) + 31) / 32;
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_block_bytes() { return sizeof(Box); }

extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_chunk_count(const cugeo_geometry_cuda_prepared_view* view) {
    return view ? chunk_count(view->regions) : 0;
}

extern "C" uint64_t cugeo_geometry_cuda_cpp_region_pair_long_ring_chunks(const cugeo_geometry_cuda_prepared_view* view) {
    // A long ring has at least kChunk edges.
    return view && view->max_ring_edges >= kChunk ? chunk_count(view->regions) : 0;
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_reset(cugeo_geometry_cuda_region_pair_control* control, void* stream) {
    if (!control) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(control, 0, sizeof(*control), cuda_stream);
    if (status != cudaSuccess) return int(status);
    return int(cudaMemsetAsync(&control->error_left, 0xff, 2 * sizeof(uint64_t), cuda_stream));
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_topology(const cugeo_geometry_cuda_prepared_view* view,
                                              const cugeo_geometry_cuda_region_pair_topology* topology,
                                              cugeo_geometry_cuda_region_pair_work* work, void* stream,
                                              const cugeo_geometry_cuda_cpp_gather_counts* extents,
                                              const uint32_t* fault) {
    if (!view || !topology || !work || (view->regions.rows && !topology->shells) ||
        (topology->ring_sides && chunk_count(view->regions) && !topology->chunk_lowest))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto& regions = view->regions;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto block_count = cugeo_geometry_cuda_cpp_region_pair_block_count(view);
    if (block_count) {
        block_boxes<<<blocks(block_count), kThreads, 0, cuda_stream>>>(
            regions, static_cast<Box*>(topology->blocks), block_count, extents, fault);
        if (const auto failed = launched(work)) return int(failed);
        const auto supers = cugeo_geometry_cuda_cpp_region_pair_superblock_count(view);
        superblock_boxes<<<blocks(supers), kThreads, 0, cuda_stream>>>(
            static_cast<const Box*>(topology->blocks), block_count,
            static_cast<Box*>(topology->superblocks), supers);
        if (const auto failed = launched(work)) return int(failed);
        const auto hypers = cugeo_geometry_cuda_cpp_region_pair_hyperblock_count(view);
        superblock_boxes<<<blocks(hypers), kThreads, 0, cuda_stream>>>(
            static_cast<const Box*>(topology->superblocks), supers,
            static_cast<Box*>(topology->hyperblocks), hypers);
        if (const auto failed = launched(work)) return int(failed);
        auto status = cudaMemsetAsync(topology->ring_starts, 0,
                                      ((regions.vertices + 31) / 32) * sizeof(uint32_t),
                                      cuda_stream);
        if (status != cudaSuccess) return int(status);
        ring_starts<<<blocks(regions.rings), kThreads, 0, cuda_stream>>>(regions,
                                                                         topology->ring_starts, extents, fault);
        if (const auto failed = launched(work)) return int(failed);
    }
    if (regions.rows) {
        const auto status = cudaMemsetAsync(topology->in_band, 1, regions.rows, cuda_stream);
        if (status != cudaSuccess) return int(status);
        rows_in_band<<<blocks(regions.vertices), kThreads, 0, cuda_stream>>>(regions,
                                                                             topology->in_band, extents, fault);
        if (const auto failed = launched(work)) return int(failed);
        shell_boxes<<<blocks(regions.rows), kThreads, 0, cuda_stream>>>(
            regions, static_cast<const Box*>(view->bounds), static_cast<Box*>(topology->shells), extents, fault);
        if (const auto failed = launched(work)) return int(failed);
    }
    if (regions.rows && topology->ring_sides) {
        const auto chunks = cugeo_geometry_cuda_cpp_region_pair_long_ring_chunks(view);
        if (chunks) {
            chunk_lowest<<<blocks(chunks * kChunkThreads, kChunkThreads), kChunkThreads, 0,
                           cuda_stream>>>(regions, topology->chunk_lowest, chunks, extents, fault);
            if (const auto failed = launched(work)) return int(failed);
        }
        ring_sides<<<blocks(regions.rings * 32), kThreads, 0, cuda_stream>>>(
            regions, view->regions.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
            topology->chunk_lowest, topology->ring_sides, extents, fault);
        if (const auto failed = launched(work)) return int(failed);
    }
    if (block_count && topology->lone_segments) {
        auto status = cudaMemsetAsync(topology->lone_segments, 0xff,
                                      block_count * sizeof(uint32_t), cuda_stream);
        if (status != cudaSuccess) return int(status);
        status = cudaMemsetAsync(topology->lone_stopped, 0, regions.rows + 1, cuda_stream);
        if (status != cudaSuccess) return int(status);
        const auto device = device_topology(*view, *topology);
        lone_segments<false><<<blocks(block_count * 32), kThreads, 0, cuda_stream>>>(
            regions, device, topology->in_band, topology->lone_segments,
            topology->lone_stopped, block_count, extents, fault);
        if (const auto failed = launched(work)) return int(failed);
        lone_segments<true><<<blocks(block_count * 32), kThreads, 0, cuda_stream>>>(
            regions, device, topology->in_band, topology->lone_segments,
            topology->lone_stopped, block_count, extents, fault);
        if (const auto failed = launched(work)) return int(failed);
    }
    return int(cudaGetLastError());
}

namespace {
bool known_relation(uint32_t key_relation) {
    return key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING ||
           key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
}
bool known_predicate(const cugeo_geometry_cuda_region_pair_predicate& predicate) {
    const auto operation = predicate.operation;
    if (operation != CUGEO_GEOMETRY_CUDA_DWITHIN && (predicate.right_first || predicate.radius != 0.))
        return false;
    return operation == CUGEO_GEOMETRY_CUDA_INTERSECTS || operation == CUGEO_GEOMETRY_CUDA_TOUCHES ||
           operation == CUGEO_GEOMETRY_CUDA_DWITHIN || containment(operation) != kAnyOverlap;
}

const Box* shells_of(const cugeo_geometry_cuda_region_pair_topology* topology) {
    return topology ? static_cast<const Box*>(topology->shells) : nullptr;
}

// A containment pass reads the shell boxes of both sides.
bool shells_present(const cugeo_geometry_cuda_region_pair_predicate& predicate,
                    const cugeo_geometry_cuda_region_pair_topology* left,
                    const cugeo_geometry_cuda_region_pair_topology* right) {
    return containment(predicate.operation) == kAnyOverlap ||
           (shells_of(left) && shells_of(right));
}
}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_region_pair_count(const cugeo_geometry_cuda_prepared_view* left,
                                           const cugeo_geometry_cuda_region_pair_topology* left_topology,
                                           const cugeo_geometry_cuda_prepared_view* right,
                                           const cugeo_geometry_cuda_region_pair_topology* right_topology,
                                           uint64_t first,
                                           uint64_t rows, uint32_t key_relation,
                                           cugeo_geometry_cuda_region_pair_predicate predicate,
                                           uint64_t* offsets, void* scratch,
                                           size_t* scratch_bytes,
                                           cugeo_geometry_cuda_region_pair_control* control,
                                           cugeo_geometry_cuda_region_pair_work* work, void* stream) {
    if (!left || !right || !scratch_bytes || !known_relation(key_relation) ||
        !known_predicate(predicate) || rows > static_cast<uint64_t>(INT64_MAX) ||
        first > left->regions.rows ||
        rows > left->regions.rows - first)
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto items = static_cast<int64_t>(rows);
    if (!scratch) {
        size_t reduce_bytes = 0, scan_bytes = 0;
        auto status = cub::DeviceReduce::Max(nullptr, reduce_bytes, offsets, &control->widest_row,
                                             items, cuda_stream);
        if (status != cudaSuccess) return int(status);
        status = cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, offsets, items, cuda_stream);
        *scratch_bytes = std::max<size_t>({reduce_bytes, scan_bytes, 1});
        return int(status);
    }
    if (!offsets || !control || !work ||
        !shells_present(predicate, left_topology, right_topology))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    auto status = cudaMemsetAsync(offsets, 0, sizeof(uint64_t), cuda_stream);
    if (status != cudaSuccess || !rows) return int(status);
    const auto reach = reach_of(predicate);
    (reach.dwithin ? count<true> : count<false>)<<<blocks(rows * 32), kThreads, 0, cuda_stream>>>(
        *left, shells_of(left_topology), *right, shells_of(right_topology),
        key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING, reach, first, rows, offsets + 1);
    status = launched(work);
    if (status != cudaSuccess) return int(status);
    return cugeo_geometry_cuda_cpp_region_pair_total(offsets, rows, scratch, *scratch_bytes, control, work,
                                       stream);
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_total(uint64_t* offsets, uint64_t rows, void* scratch,
                                           size_t scratch_bytes,
                                           cugeo_geometry_cuda_region_pair_control* control,
                                           cugeo_geometry_cuda_region_pair_work* work, void* stream) {
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto items = static_cast<int64_t>(rows);
    auto bytes = scratch_bytes;
    auto status = primitive(work, cub::DeviceReduce::Max(scratch, bytes, offsets + 1,
                                                         &control->widest_row, items,
                                                         cuda_stream));
    if (status != cudaSuccess) return int(status);
    bytes = scratch_bytes;
    status = primitive(
        work, cub::DeviceScan::InclusiveSum(scratch, bytes, offsets + 1, items, cuda_stream));
    if (status != cudaSuccess) return int(status);
    record_total<<<1, 1, 0, cuda_stream>>>(offsets, rows, control);
    return int(launched(work));
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_plan(const uint64_t* offsets, uint64_t rows,
                                          uint64_t begin, uint64_t budget,
                                          cugeo_geometry_cuda_region_pair_control* control, void* stream) {
    if (!offsets || !control || begin >= rows) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    plan<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(offsets, rows, begin, budget, control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_fill(const cugeo_geometry_cuda_prepared_view* left,
                                          const cugeo_geometry_cuda_region_pair_topology* left_topology,
                                          const cugeo_geometry_cuda_prepared_view* right,
                                          const cugeo_geometry_cuda_region_pair_topology* right_topology,
                                          uint64_t first,
                                          uint64_t begin, uint64_t end, uint32_t key_relation,
                                          cugeo_geometry_cuda_region_pair_predicate predicate,
                                          const uint64_t* offsets,
                                          cugeo_geometry_cuda_region_pair_candidate* candidates,
                                          cugeo_geometry_cuda_region_pair_control* control, void* stream) {
    if (!left || !right || !offsets || !control || end < begin || !known_relation(key_relation) ||
        !known_predicate(predicate) || !shells_present(predicate, left_topology, right_topology))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    if (end == begin) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    const auto reach = reach_of(predicate);
    (reach.dwithin ? fill<true> : fill<false>)<<<blocks((end - begin) * 32), kThreads, 0,
                                                 static_cast<cudaStream_t>(stream)>>>(
        *left, shells_of(left_topology), *right, shells_of(right_topology),
        key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING, reach, first, begin, end, offsets,
        candidates, control);
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_flags(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_region_pair_topology* left_topology,
    const cugeo_geometry_cuda_prepared_view* right, const cugeo_geometry_cuda_region_pair_topology* right_topology,
    cugeo_geometry_cuda_region_pair_predicate predicate, const cugeo_geometry_cuda_region_pair_candidate* candidates,
    uint64_t count, uint8_t* flags, void* scratch, size_t scratch_bytes,
    cugeo_geometry_cuda_region_pair_control* control, cugeo_geometry_cuda_region_pair_work* work, void* stream,
    const uint64_t* active, const cugeo_geometry_cuda_cpp_gather_counts* left_extents,
    const cugeo_geometry_cuda_cpp_gather_counts* right_extents) {
    const auto operation = predicate.operation;
    if ((active || left_extents || right_extents) &&
        operation != CUGEO_GEOMETRY_CUDA_INTERSECTS && operation != CUGEO_GEOMETRY_CUDA_CONTAINS) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const bool dwithin = operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    const bool relate = operation != CUGEO_GEOMETRY_CUDA_INTERSECTS && !dwithin;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaSuccess;
    if (dwithin) {
        refine_within<<<blocks(count * 32, kRefineThreads), kRefineThreads, 0, cuda_stream>>>(
            *left, *right, predicate.right_first != 0, predicate.radius, candidates, count, flags);
        status = launched(work);
    } else if (!relate) {
        int device = 0, sms = 0, per_sm = 0;
        status = cudaMemsetAsync(flags, 0, cugeo_geometry_cuda_region_pair_flag_bytes(count), cuda_stream);
        if (status == cudaSuccess) status = cudaGetDevice(&device);
        if (status == cudaSuccess)
            status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (status == cudaSuccess)
            status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, refine<true>, kRefineThreads, 0);
        if (status != cudaSuccess) return int(status);
        // A batch with fewer warps than the device holds at once runs head,
        // then rest on that full grid, which the slices of its pairs share.
        const uint64_t resident = uint64_t(std::max(1, sms * per_sm)) * kRefineThreads;
        const auto left_device = device_topology(*left, *left_topology);
        const auto right_device = device_topology(*right, *right_topology);
        auto launch = [&](auto kernel, warp::Stage run, uint64_t threads) {
            kernel<<<blocks(threads, kRefineThreads), kRefineThreads, 0, cuda_stream>>>(
                run, *left, left_device, left_topology->in_band,
                static_cast<const Box*>(left_topology->shells), *right, right_device,
                right_topology->in_band, static_cast<const Box*>(right_topology->shells),
                candidates, count, flags, control, active, left_extents, right_extents, resident);
            return launched(work);
        };
        if (count * 32 >= resident)
            status = launch(refine<false>, warp::Stage::whole, count * 32);
        if (status == cudaSuccess && (active || count * 32 < resident)) {
            status = launch(refine<true>, warp::Stage::head, count * 32);
            if (status == cudaSuccess) status = launch(refine<true>, warp::Stage::rest, resident);
        }
    } else {
        status = static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_region_pair_relate(
            left, left_topology, right, right_topology, operation, candidates, count, flags,
            scratch, scratch_bytes, control, work, stream, active, left_extents, right_extents));
    }
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_refine(const cugeo_geometry_cuda_prepared_view* left,
                                            const cugeo_geometry_cuda_region_pair_topology* left_topology,
                                            const cugeo_geometry_cuda_prepared_view* right,
                                            const cugeo_geometry_cuda_region_pair_topology* right_topology,
                                            cugeo_geometry_cuda_region_pair_predicate predicate,
                                            const cugeo_geometry_cuda_region_pair_candidate* candidates,
                                            uint64_t count, uint8_t* flags,
                                            cugeo_geometry_cuda_region_pair_candidate* matches,
                                            void* scratch, size_t* scratch_bytes,
                                            cugeo_geometry_cuda_region_pair_control* control,
                                            cugeo_geometry_cuda_region_pair_work* work, void* stream) {
    const auto operation = predicate.operation;
    const bool dwithin = operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    if (!left || !right || (!dwithin && (!left_topology || !right_topology)) || !scratch_bytes ||
        !known_predicate(predicate) || count > static_cast<uint64_t>(INT64_MAX))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto items = static_cast<int64_t>(count);
    // Relate scratch follows the compaction's, 256-byte aligned.
    size_t select_bytes = 0;
    auto status = cub::DeviceSelect::Flagged(nullptr, select_bytes, candidates, flags, matches,
                                             &control->matches, items, cuda_stream);
    if (status != cudaSuccess) return int(status);
    select_bytes = (std::max<size_t>(select_bytes, 1) + 255) / 256 * 256;
    size_t relate_bytes = 0;
    const bool relate = operation != CUGEO_GEOMETRY_CUDA_INTERSECTS && !dwithin;
    if (relate) {
        const auto sized = cugeo_geometry_cuda_cpp_region_pair_relate_bytes(count, &relate_bytes);
        if (sized != cudaSuccess) return sized;
    }
    if (!scratch) {
        *scratch_bytes = select_bytes + relate_bytes;
        return cudaSuccess;
    }
    if (*scratch_bytes < select_bytes + relate_bytes) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    if (!control || !work || (count && (!candidates || !flags || !matches)))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    if (!count) return int(cudaMemsetAsync(&control->matches, 0, sizeof(uint64_t), cuda_stream));
    status = static_cast<cudaError_t>(cugeo_geometry_cuda_cpp_region_pair_flags(
        left, left_topology, right, right_topology, predicate, candidates, count, flags,
        static_cast<uint8_t*>(scratch) + select_bytes, relate_bytes, control, work, stream, nullptr, nullptr, nullptr));
    if (status != cudaSuccess) return int(status);
    auto bytes = select_bytes;
    return int(primitive(work, cub::DeviceSelect::Flagged(scratch, bytes, candidates, flags,
                                                          matches, &control->matches, items,
                                                          cuda_stream)));
}

namespace {
struct LeftRow {
    __device__ uint64_t operator()(const cugeo_geometry_cuda_region_pair_candidate& pair) const { return pair.left; }
};
struct RightRow {
    __device__ uint64_t operator()(const cugeo_geometry_cuda_region_pair_candidate& pair) const { return pair.right; }
};
}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_region_pair_first_match(
    const cugeo_geometry_cuda_prepared_view* left, const cugeo_geometry_cuda_region_pair_topology* left_topology,
    const cugeo_geometry_cuda_prepared_view* right, const cugeo_geometry_cuda_region_pair_topology* right_topology,
    uint64_t first, uint64_t begin, uint64_t end, cugeo_geometry_cuda_region_pair_candidate* rows,
    uint8_t* flags, cugeo_geometry_cuda_region_pair_candidate* matches, cugeo_geometry_cuda_region_pair_candidate* refusals,
    uint8_t* refused_flags, uint64_t* refused_left_ids, uint64_t* refused_right_ids,
    void* scratch, size_t* scratch_bytes, cugeo_geometry_cuda_region_pair_control* control,
    cugeo_geometry_cuda_region_pair_work* work, void* stream) {
    if (!left || !right || !scratch_bytes || end < begin ||
        end - begin > static_cast<uint64_t>(INT64_MAX))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto items = static_cast<int64_t>(end - begin);
    const auto lefts = cuda::make_transform_iterator(refusals, LeftRow{});
    const auto rights = cuda::make_transform_iterator(refusals, RightRow{});
    size_t select_bytes = 0, refused_bytes = 0;
    auto status = cub::DeviceSelect::Flagged(nullptr, select_bytes, rows, flags, matches,
                                             &control->matches, items, cuda_stream);
    if (status != cudaSuccess) return int(status);
    status = cub::DeviceSelect::Flagged(nullptr, refused_bytes, lefts, refused_flags,
                                        refused_left_ids, &control->refused_batch, items, cuda_stream);
    if (status != cudaSuccess) return int(status);
    select_bytes = std::max(select_bytes, refused_bytes);
    if (!scratch) {
        *scratch_bytes = std::max<size_t>(select_bytes, 1);
        return cudaSuccess;
    }
    const bool refused = refused_left_ids != nullptr;
    if (*scratch_bytes < select_bytes || !left_topology || !right_topology ||
        !left_topology->shells || !right_topology->shells || !control || !work ||
        first > left->regions.rows || end > left->regions.rows - first ||
        refused != (refused_right_ids != nullptr) ||
        (items && (!rows || !flags || !matches || (refused && (!refusals || !refused_flags)))))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    if (!items) return int(cudaMemsetAsync(&control->matches, 0, sizeof(uint64_t), cuda_stream));
    first_match<<<blocks(uint64_t(items) * 32, kRefineThreads), kRefineThreads, 0, cuda_stream>>>(
        *left, device_topology(*left, *left_topology), left_topology->in_band,
        static_cast<const Box*>(left_topology->shells), *right,
        device_topology(*right, *right_topology), right_topology->in_band,
        static_cast<const Box*>(right_topology->shells), first, begin, end, rows, flags,
        refused ? refusals : nullptr, refused_flags, control);
    status = launched(work);
    if (status != cudaSuccess) return int(status);
    auto bytes = select_bytes;
    status = primitive(work, cub::DeviceSelect::Flagged(scratch, bytes, rows, flags, matches,
                                                        &control->matches, items, cuda_stream));
    if (status != cudaSuccess || !refused) return int(status);
    bytes = select_bytes;
    status = primitive(work, cub::DeviceSelect::Flagged(scratch, bytes, lefts, refused_flags,
                                                        refused_left_ids, &control->refused_batch,
                                                        items, cuda_stream));
    if (status != cudaSuccess) return int(status);
    bytes = select_bytes;
    return int(primitive(work, cub::DeviceSelect::Flagged(scratch, bytes, rights, refused_flags,
                                                          refused_right_ids, &control->refused_batch,
                                                          items, cuda_stream)));
}

extern "C" int cugeo_geometry_cuda_cpp_region_pair_emit(const cugeo_geometry_cuda_prepared_view* left,
                                          const cugeo_geometry_cuda_prepared_view* right,
                                          const cugeo_geometry_cuda_region_pair_candidate* matches,
                                          uint64_t from, uint64_t count, uint64_t* left_rows,
                                          uint64_t* right_rows, uint64_t at, void* stream) {
    if (!left || !right || (count && (!matches || !left_rows || !right_rows)))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    if (!count) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    emit<<<blocks(count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        *left, *right, matches, from, count, left_rows, right_rows, at);
    return int(cudaGetLastError());
}
