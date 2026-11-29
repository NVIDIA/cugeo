// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "edge_block_size.h"
#include "profile_bounds.cuh"
#include "region_region.cuh"
#include "region_view.cuh"
#include "point_region_y_directory.cuh"

// Three-way ring/component location; contracts/point-region-semantics.md
// states its arithmetic.
namespace cugeo_geometry_cuda::geometry {
enum Location : int { Outside=0, Boundary=1, Interior=2 };
// Prepared topology keeps conservative Y bounds and the X maximum for
// consecutive edge blocks. The bounds are global-coordinate aligned, so a
// block may harmlessly include endpoints from adjacent rings/rows.  A caller
// still caps every skip at the current ring's remaining edge count. A block
// whose xmax lies below a Point's xmin holds only edges wholly west of the
// Point, which neither wind nor are Boundary (fragments/point_region_group.cuh).
struct EdgeBounds { float ymin,ymax,xmax; };
struct State {
    uint64_t zone,part,ring,edge;
    uint64_t directory_position,directory_end;
    int64_t winding;
    int done;
};
struct PointRegionStepResult {
    int location;
    uint64_t consumed_work;
};
constexpr uint64_t point_region_y_directory_edge_chunk=32;
struct NoSkip {
    __device__ uint64_t operator()(uint64_t,uint64_t,uint64_t) const { return 0; }
};
// Two-level conservative skip: an optional superblock range, then the 32-edge
// block range. Each level only rejects edges whose outward Y interval cannot
// reach the point envelope, and every skip is capped by the ring remainder.
struct EdgeRangeSkip {
    const EdgeBounds* bounds;
    Box point;
    const EdgeBounds* superblocks=nullptr;
    __device__ uint64_t operator()(uint64_t edge,uint64_t ring_edge,uint64_t remaining) const {
        if (superblocks && (!ring_edge || edge%edge_superblock_size==0)) {
            const auto b=superblocks[edge/edge_superblock_size];
            if (point.ymin>b.ymax || point.ymax<b.ymin)
                return min(remaining,edge_superblock_size-edge%edge_superblock_size);
        }
        if (bounds && (!ring_edge || edge%edge_block_size==0)) {
            const auto b=bounds[edge/edge_block_size];
            if (point.ymin>b.ymax || point.ymax<b.ymin)
                return min(remaining,edge_block_size-edge%edge_block_size);
        }
        return 0;
    }
};
// directory_end sentinel: this (point, part) uses fixed ranges. The decision
// is made once when the part is entered and survives its ring transitions.
constexpr uint64_t point_region_y_fixed_part=UINT64_MAX;
template<bool DirectoryState,class S>
__device__ __forceinline__ void reset_directory_state(S& s) {
    if constexpr (DirectoryState) {
        s.directory_position=UINT64_MAX;
        s.directory_end=0;
    }
}
template<bool DirectoryState,class S>
__device__ __forceinline__ void reset_ring_directory_state(S& s) {
    if constexpr (DirectoryState) {
        if (s.directory_end!=point_region_y_fixed_part) {
            s.directory_position=UINT64_MAX;
            s.directory_end=0;
        }
    }
}
template<bool DirectoryState=true,class S>
__device__ __forceinline__ void begin_part(S& s,uint64_t part) {
    s.part=part; s.ring=UINT64_MAX; s.edge=0; s.winding=0;
    reset_directory_state<DirectoryState>(s);
}
template<bool DirectoryState=true,class S>
__device__ __forceinline__ void next_part(S& s) {
    begin_part<DirectoryState>(s,s.part+1);
}

// Integer image of a finite binary64 value that preserves its order and
// equality: a < b iff order_key(a) < order_key(b), a == b iff the keys are
// equal (so +0 and -0 share key 0). Prepared coordinates are validated
// finite, and a Point reaches this evaluator only through coarse admission,
// which admits no Point with a non-finite X or Y (predicate.cuh,
// point_region_box). Comparisons of coordinates then run on the integer
// pipes instead of the (on many GPUs much narrower) binary64 pipe; they
// are the same comparisons, not an approximation.
__device__ __forceinline__ long long order_key(double value) {
    const auto bits=__double_as_longlong(value);
    return bits>=0 ? bits : -(bits&0x7fffffffffffffffLL);
}

// edge_step_xy without Exact: the filter declined, and neither winding nor
// the location changed; the caller decides the edge again with Exact.
constexpr int Undecided=-2;

// Sole directed-edge evaluator for every unpruned, fixed-block, part/bin,
// cooperative and coverage traversal; physical indexes may decide that an
// edge is irrelevant, but boundary and winding reach this function
// unchanged. edge_step_xy is the arithmetic; edge_step only loads the
// directed edge. Coordinate comparisons use order_key. The side of P is the
// exact sign of (B - A) x (P - A), so for finite coordinates Boundary means P
// lies on the closed segment and the winding is P's true winding number.
// With Exact the sign is region_region::orient_finite_inline's. Without it,
// only region_region::finite_filter runs, and an edge it does not decide
// returns Undecided: hot loops keep the integer tail out of their registers
// and evaluate such an edge again with Exact elsewhere.
template<bool Exact=true>
__device__ __forceinline__ int edge_step_xy(
    int64_t& winding,double ax,double ay,double bx,double by,double px,double py,
    unsigned long long* sensitive=nullptr) {
    const auto kay=order_key(ay),kby=order_key(by),kpy=order_key(py);
    // (ax==bx && ay==by) || py<fmin(ay,by) || py>fmax(ay,by)
    if ((kay==kby && order_key(ax)==order_key(bx)) ||
        kpy<(kay<kby ? kay : kby) || kpy>(kay<kby ? kby : kay)) return -1;
    const auto kax=order_key(ax),kbx=order_key(bx),kpx=order_key(px);
    // px>fmax(ax,bx): the edge lies wholly west of P, off its eastward ray.
    if (kpx>(kax<kbx ? kbx : kax)) return -1;
    // px<fmin(ax,bx): the edge lies wholly east of P and crosses its
    // eastward ray exactly where the half-open Y range holds py.
    if (kpx<(kax<kbx ? kax : kbx)) {
        if (kay<=kpy && kpy<kby) ++winding;
        else if (kby<=kpy && kpy<kay) --winding;
        return -1;
    }
    int side=0;
    if constexpr (Exact) side=region_region::orient_finite_inline(ax,ay,bx,by,px,py);
    else if (!region_region::finite_filter(ax,ay,bx,by,px,py,side)) return Undecided;
    if (side==0) {
        if (sensitive) atomicAdd(sensitive,1ull);
        return Boundary;
    }
    // ay<=py && py<by && side>0, and by<=py && py<ay && side<0
    if (kay<=kpy && kpy<kby && side>0) ++winding;
    else if (kby<=kpy && kpy<kay && side<0) --winding;
    return -1;
}
template<bool Exact=true,class Region>
__device__ __forceinline__ int edge_step(
    int64_t& winding,const Region& z,uint64_t a,double px,double py,
    unsigned long long* sensitive=nullptr) {
    return edge_step_xy<Exact>(winding,xy(z,a,0),xy(z,a,1),xy(z,a+1,0),xy(z,a+1,1),
                               px,py,sensitive);
}

// A Point has no boundary, so equality classifies its sole vertex as
// interior. Coordinate equality identifies both signs of zero.
template<class Region>
__device__ __forceinline__ int point_vertex_location(const Region& z,uint64_t vertex,double px,double py) {
    return order_key(xy(z,vertex,0))==order_key(px) && order_key(xy(z,vertex,1))==order_key(py)
        ? Interior : Outside;
}

// The location of (px, py) in imaged row `zone` (GeometryColumn::imaged):
// the region rule of contracts/validity.md, region_region::classify_row with
// exact orientation, which decides every finite input, in registers: the
// traversal kernels admit no local memory. Its registers make a separate
// kernel variant worthwhile (step's Images).
__device__ __forceinline__ int imaged_location(const RegionView& z,uint64_t zone,double px,
                                                   double py) {
    auto support=region_region::OrientationSupport::supported;
    const auto location=region_region::classify_row<true>(z,zone,px,py,support);
    return location==region_region::PointLocation::boundary ? Boundary
         : location==region_region::PointLocation::interior ? Interior : Outside;
}

template<bool DirectoryState=true,class S>
__device__ __forceinline__ int finish_ring(S& s,uint64_t first,uint64_t last) {
    const int location=s.winding ? Interior : Outside;
    if ((s.ring==first && location==Outside) ||
        (s.ring!=first && location==Interior)) {
        next_part<DirectoryState>(s); return -1;
    }
    ++s.ring; s.edge=0; s.winding=0;
    reset_ring_directory_state<DirectoryState>(s);
    return s.ring==last ? Interior : -1;
}
// One bounded edge or structural transition. Negative means resumable. A
// completed row is Outside/Boundary/Interior. Shell and hole roles come from
// original part offsets. The walk stops on the first boundary or completed
// interior part in original order; outside/hole-interior continues.
// Empty components contribute Outside. The optional skip
// policy may only reject edges whose outward Y interval cannot reach the point;
// it does not replace any orientation, boundary or winding decision. Images
// locates an imaged row (GeometryColumn::imaged) whole by imaged_location; a
// caller sets it exactly when predicate.cuh's reads_images holds. Without
// Exact, an edge the filter does not decide returns Undecided (edge_step_xy)
// after the walk has moved past it, and the caller walks the row again with
// Exact.
template<bool DirectoryState=true,bool Images=false,bool Exact=true,class S,class Region,class Skip>
__device__ __forceinline__ int step(S& s,const Region& z,double px,double py,Skip skip,
                                    unsigned long long* sensitive=nullptr,
                                    uint64_t* edge_visits=nullptr,uint64_t* edge_skips=nullptr) {
    if constexpr (Images)
        if (z.imaged(z.operand_rows.slot(s.zone))) return imaged_location(z,s.zone,px,py);
    if (s.part==z.row_parts[z.operand_rows.offset(s.zone, true)]) return Outside;
    const auto first=z.part_rings[s.part],last=z.part_rings[s.part+1];
    if (first==last) { next_part<DirectoryState>(s); return -1; }
    if (s.ring==UINT64_MAX) { s.ring=first; s.edge=0; s.winding=0; }
    const auto begin=z.ring_coordinates[s.ring],end=z.ring_coordinates[s.ring+1];
    if (end-begin==1 && z.families[z.operand_rows.slot(s.zone)]==1) return point_vertex_location(z,begin,px,py);
    if (s.edge==end-begin-1)
        return finish_ring<DirectoryState>(s,first,last);
    const auto skipped=skip(begin+s.edge,s.edge,end-begin-1-s.edge);
    if (skipped) { if (edge_skips) *edge_skips+=skipped; s.edge+=skipped; return -1; }
    if (edge_visits) ++*edge_visits;
    const auto a=begin+s.edge++;
    return edge_step<Exact>(s.winding,z,a,px,py,sensitive);
}

// Traverse one structural transition or a bounded contiguous run of selected
// edges. Segment entries are globally edge-sorted, so shell/hole/part order and
// early terminal behavior are identical to step(). Every evaluated edge debits
// one unit from the caller's continuation budget. A part without a directory,
// or a point envelope straddling a bin boundary, takes fixed edge-range steps
// instead. That choice is made once when the part is entered, cached in
// directory_end, and is deterministic per (point, part), so a part is never
// traversed half through each path. Images is step's.
template<bool Images=false,class S,class Region>
__device__ __forceinline__ PointRegionStepResult directory_step_bounded(
    S& s,const Region& z,double px,double py,const PointRegionYDirectory& directory,
    EdgeRangeSkip fallback,uint64_t work_remaining,
    unsigned long long* sensitive=nullptr,
    uint64_t* edge_visits=nullptr,uint64_t* edge_skips=nullptr) {
    if constexpr (Images)
        if (z.imaged(z.operand_rows.slot(s.zone))) return {imaged_location(z,s.zone,px,py),1};
    if (s.part==z.row_parts[z.operand_rows.offset(s.zone, true)]) return {Outside,1};
    if (s.directory_end==point_region_y_fixed_part)
        return {step<true>(s,z,px,py,fallback,sensitive,edge_visits,edge_skips),1};
    const auto first=z.part_rings[s.part],last=z.part_rings[s.part+1];
    if (first==last) { next_part<true>(s); return {-1,1}; }
    if (s.ring==UINT64_MAX) {
        s.ring=first; s.edge=0; s.winding=0;
        s.directory_position=UINT64_MAX; s.directory_end=0;
    }
    const auto begin=z.ring_coordinates[s.ring];
    const auto end=z.ring_coordinates[s.ring+1];
    if (s.directory_position==UINT64_MAX) {
        uint64_t slot=0;
        if (!point_region_y_directory_slot(directory,s.part,point_box(px,py),&slot)) {
            // Decided once per (point, part); the part is still at its first
            // ring with no edge consumed, so fixed traversal starts cleanly.
            s.directory_end=point_region_y_fixed_part;
            return {step<true>(s,z,px,py,fallback,sensitive,edge_visits,edge_skips),1};
        }
        const auto segment_begin=directory.offsets[slot];
        const auto segment_end=directory.offsets[slot+1];
        s.directory_position=point_region_y_lower_bound(
            directory.entries,segment_begin,segment_end,begin);
        s.directory_end=point_region_y_lower_bound(
            directory.entries,s.directory_position,segment_end,end-1);
        if (edge_skips) *edge_skips+=(end-begin-1)-(s.directory_end-s.directory_position);
    }
    if (s.directory_position==s.directory_end)
        return {finish_ring<true>(s,first,last),1};
    const auto available=s.directory_end-s.directory_position;
    const auto selected=min(point_region_y_directory_edge_chunk,
                            min(work_remaining,available));
    #pragma unroll 1
    for (uint64_t offset=0;offset<selected;++offset) {
        const auto a=directory.entries[s.directory_position++];
        if (edge_visits) ++*edge_visits;
        const auto location=edge_step(s.winding,z,a,px,py,sensitive);
        if (location>=0) return {location,offset+1};
    }
    return {-1,selected};
}

// Single-step compatibility for focused topology probes and callers that do
// not own a multi-transition continuation budget.
template<class S,class Region>
__device__ __forceinline__ int directory_step(
    S& s,const Region& z,double px,double py,const PointRegionYDirectory& directory,
    EdgeRangeSkip fallback,unsigned long long* sensitive=nullptr,
    uint64_t* edge_visits=nullptr,uint64_t* edge_skips=nullptr) {
    return directory_step_bounded(s,z,px,py,directory,fallback,1,sensitive,
                                  edge_visits,edge_skips).location;
}

// Compile-time path selection keeps the exact edge/ring/part state machine in
// this one authority. Fixed traversal does not read or reset optional
// directory fields even though callers retain one allocation/state layout.
// Images is step's.
template<bool UseDirectory,bool Images=false,class S,class Region>
__device__ __forceinline__ PointRegionStepResult point_region_step(
    S& s,const Region& z,double px,double py,
    const PointRegionYDirectory* directory,EdgeRangeSkip fallback,
    uint64_t work_remaining,
    unsigned long long* sensitive=nullptr,uint64_t* edge_visits=nullptr,
    uint64_t* edge_skips=nullptr) {
    if constexpr (UseDirectory)
        return directory_step_bounded<Images>(s,z,px,py,*directory,fallback,
                                              work_remaining,sensitive,edge_visits,
                                              edge_skips);
    else
        return {step<false,Images>(s,z,px,py,fallback,sensitive,edge_visits,
                                   edge_skips),1};
}
}
