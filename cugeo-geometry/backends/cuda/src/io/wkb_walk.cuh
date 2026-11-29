// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "wkb_record.cuh"
#include "wkb_states.h"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cstdint>

namespace {
__device__ __forceinline__ bool closed(const uint8_t* payload,uint64_t first,uint64_t last) {
    return wkb_same_xy(bytes_le(payload+first),bytes_le(payload+first+8),
                       bytes_le(payload+last),bytes_le(payload+last+8));
}

// The walk of one record body after its header: Points, LineStrings and
// Polygons are leaves; a multi geometry queues `members` leaves of one family,
// read before anything queued earlier; a GeometryCollection queues members
// of any family. WKB is depth first, so a multi's leaves always follow it
// directly and a single counter per kind of queue suffices: the walk needs no
// stack at any nesting depth. Every member read consumes at least its five
// header bytes or fails, so the walk ends within payload/5 members; counts
// in the ordinary policy are not checked against remaining bytes up front, so a member's own
// failure is reported before a later truncation, in record order, as the
// decoder does for multi geometries.
constexpr uint64_t pending_limit=uint64_t(1)<<62;
// Collapse all-EMPTY collections to a zero-member header only when the
// policy requests ST_AsBinary semantics; lossless walks retain members.
struct OrdinaryPolicy { static constexpr bool lossless=false,finite=false,collapses=false; };
struct DecodePolicy { static constexpr bool lossless=false,finite=true,collapses=false; };
struct PrivatePolicy {
    static constexpr bool lossless=true,finite=false,collapses=false;
    const uint64_t* exceptions;
    uint64_t next,last;
    uint64_t parts=0,empty_parts=0,rings=0,vertices=0;
    bool claims_valid=true;
    uint64_t fields=0;
    __device__ void header(uint64_t,uint32_t,unsigned,uint32_t,bool,uint8_t) { ++fields; }
    __device__ void number(uint64_t,uint32_t,uint8_t) { ++fields; }
    __device__ void coordinates(uint64_t,uint64_t bytes,uint8_t) { fields+=bytes!=0; }
    __device__ bool point(uint64_t header,const uint8_t* coordinates,uint8_t order) {
        const bool named=next<last && exceptions[next]==header;
        if (next<last && exceptions[next]<header) claims_valid=false;
        const bool nan=isnan(f64(coordinates,order)) && isnan(f64(coordinates+8,order));
        if (named) { ++next;claims_valid=claims_valid && nan; }
        return named || !nan;
    }
    // A Point, LineString or Polygon member whose header is at `header` ends
    // before `end`; nonempty when it holds a vertex.
    __device__ void component(uint64_t,uint64_t,uint32_t,bool) {}
};
__device__ __forceinline__ bool finite_xy(const uint8_t* payload,uint64_t first,uint64_t count,
                                          uint64_t stride,uint8_t order) {
    for (uint64_t i=0;i<count;++i) {
        const uint8_t* p=payload+first+i*stride;
        if (!isfinite(f64(p,order)) || !isfinite(f64(p+8,order))) return false;
    }
    return true;
}
template<class Policy>
struct Walk:Policy {
    const uint8_t* payload;uint64_t cursor,end;unsigned dimension;uint64_t stride;
    uint32_t state=0;           // 0 or the first CUGEO_GEOMETRY_CUDA_WKB_ROW_* failure
    bool nonempty=false,unclosed=false,nonfinite=false;
    uint64_t pending=0;         // GeometryCollection members not yet read
    uint64_t leaves=0;          // multi members not yet read, all of family `leaf`
    uint32_t leaf=0;

    __device__ bool fail(uint32_t status) { state=status;return false; }
    __device__ bool count(uint8_t order,uint32_t& value) {
        if (!take(cursor,end,4)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
        value=u32(payload+cursor-4,order);
        if constexpr (Policy::lossless) this->number(cursor-4,value,order);
        if constexpr (!Policy::lossless)
            return count_overflow(value) ? fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW) : true;
        return true;
    }
    __device__ bool body(uint32_t family,uint8_t order,uint64_t header=0) {
        uint32_t n=0;
        switch (family) {
        case 1:
            if (!take(cursor,end,stride)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
            if constexpr (Policy::lossless) this->coordinates(cursor-stride,stride,order);
            if constexpr (Policy::lossless) {
                const bool present=this->point(header,payload+cursor-stride,order);
                ++this->parts;this->empty_parts+=!present;this->vertices+=present;
                nonempty=nonempty || present;
            } else if constexpr (Policy::finite) {
                const unsigned point=classify_point(payload,cursor-stride,order,dimension);
                nonempty=nonempty || point==0;nonfinite=nonfinite || point==2;
            } else {
                // Ordinary WKB parsing treats NaN XY as EMPTY regardless of Z/M.
                nonempty=nonempty || !(isnan(f64(payload+cursor-stride,order)) &&
                                       isnan(f64(payload+cursor-stride+8,order)));
            }
            return true;
        case 2:
            if (!count(order,n)) return false;
            if constexpr (!Policy::lossless)
                if (n==1) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS);
            if (uint64_t(n)>(end-cursor)/stride) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
            if constexpr (Policy::lossless) this->coordinates(cursor,uint64_t(n)*stride,order);
            if constexpr (Policy::finite) nonfinite=nonfinite || !finite_xy(payload,cursor,n,stride,order);
            cursor+=uint64_t(n)*stride;nonempty=nonempty || n>0;
            if constexpr (Policy::lossless) {
                ++this->parts;this->empty_parts+=n==0;this->vertices+=n;
            }
            return true;
        case 3:
            if (!count(order,n)) return false;
            if constexpr (Policy::lossless) {
                ++this->parts;this->empty_parts+=n==0;this->rings+=n;
            }
            for (uint32_t ring=0;ring<n;++ring) {
                uint32_t points=0;
                if (!count(order,points)) return false;
                if (points<4) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS);
                if (uint64_t(points)>(end-cursor)/stride) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
                unclosed=unclosed || !closed(payload,cursor,cursor+uint64_t(points-1)*stride);
                if constexpr (Policy::lossless) this->coordinates(cursor,uint64_t(points)*stride,order);
                if constexpr (Policy::finite) nonfinite=nonfinite || !finite_xy(payload,cursor,points,stride,order);
                cursor+=uint64_t(points)*stride;
                if constexpr (Policy::lossless) this->vertices+=points;
            }
            nonempty=nonempty || n>0;
            return true;
        case 4: case 5: case 6:
            if constexpr (Policy::collapses)
                if (this->collapsing() && !this->open(cursor,pending+leaves,order) && collapsed(family,order)) return !state;
            if (!count(order,n)) return false;
            leaves=n;leaf=family-3;
            return true;
        default:  // 7, the only other family wkb_type admits
            if constexpr (Policy::collapses)
                if (this->collapsing() && !this->open(cursor,pending+leaves,order) && collapsed(family,order)) return !state;
            if (!count(order,n)) return false;
            if constexpr (Policy::lossless) {
                // Each pending member needs a header in the remaining record.
                if (pending>(end-cursor)/5 || n>(end-cursor)/5-pending)
                    return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
                pending+=n;
            } else {
                // Saturates above any representable ordinary record, so a
                // lying count still ends as truncation, in record order.
                pending=n>pending_limit-pending ? pending_limit : pending+n;
            }
            return true;
        }
    }
    // Walks the collection whose count is at `cursor` ahead, up to its first
    // nonempty leaf. False when it has one, after handing the policy the
    // lowest queue level before that leaf (found); otherwise true, with the
    // failure in `state` or the count word and members handed to
    // empty_collection and walked past, Point claims included.
    __device__ __noinline__ bool collapsed(uint32_t family,uint8_t order) {
        Walk<PrivatePolicy> ahead{};
        ahead.payload=payload;ahead.cursor=cursor;ahead.end=end;ahead.dimension=dimension;ahead.stride=stride;
        ahead.exceptions=this->exceptions;ahead.next=this->next;ahead.last=this->last;
        uint64_t lowest=UINT64_MAX;
        bool mixed=false,good=ahead.body(family,order);
        while (good && !ahead.nonempty && (ahead.leaves || ahead.pending)) {
            good=ahead.member(order,mixed);
            if (good && !ahead.nonempty && ahead.pending+ahead.leaves<lowest) lowest=ahead.pending+ahead.leaves;
        }
        if (!good) { state=ahead.state;return true; }
        if (ahead.nonempty) {
            this->found(lowest==UINT64_MAX ? UINT64_MAX : pending+leaves+lowest);
            return false;
        }
        this->empty_collection(cursor,ahead.cursor-cursor,order);
        cursor=ahead.cursor;unclosed=unclosed || ahead.unclosed;
        this->next=ahead.next;this->claims_valid=this->claims_valid && ahead.claims_valid;
        this->parts+=ahead.parts;this->empty_parts+=ahead.empty_parts;
        this->rings+=ahead.rings;this->vertices+=ahead.vertices;
        return true;
    }
    // Reads the next queued member's header and body; `mixed` records a
    // member byte order that differs from the root's.
    __device__ bool member(uint8_t root_order,bool& mixed) {
        const bool constrained=leaves!=0;
        if (constrained) --leaves; else --pending;
        if (end-cursor<5) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
        const uint8_t order=payload[cursor];
        if (order>1) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER);
        const WkbType child=wkb_type(u32(payload+cursor+1,order));
        if (child.status) return fail(child.status);
        if (constrained && child.family!=leaf) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH);
        const uint64_t header=cursor;
        if constexpr (Policy::lossless) {
            cursor+=5;
            if (!take(cursor,end,child.srid_bytes)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
            if (child.dimension!=dimension) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH);
        } else {
            if (child.srid_bytes) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID);
            if (child.dimension!=dimension) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH);
            mixed=mixed || order!=root_order;cursor+=5;
        }
        if constexpr (Policy::lossless) {
            this->header(header,child.family,child.dimension,child.srid_bytes,false,order);
            const uint64_t vertices=this->vertices;
            if (!body(child.family,order,header)) return false;
            if (child.family<=3) this->component(header,cursor,child.family,this->vertices!=vertices);
            if constexpr (Policy::collapses) if (this->collapsing()) {
                if (child.family<=3 && this->vertices!=vertices) this->clear();
                this->complete(pending+leaves,cursor);
            }
            return true;
        }
        return body(child.family,order,header);
    }
};

__device__ inline cugeo_geometry_cuda_cpp_wkb_validation private_wkb_row(cugeo_geometry_cuda_cpp_wkb_view v,uint64_t row,int32_t srid) {
    cugeo_geometry_cuda_cpp_wkb_validation result{};
    const int64_t a=v.offsets[row],b=v.ends ? v.ends[row] : v.offsets[row+1];
    if (a<0 || b<a || uint64_t(b)>v.payload_bytes || v.states[row]>CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        result.malformed=1;return result;
    }
    const auto begin=cugeo_geometry_cuda_cpp_wkb_claim_begin(v,uint64_t(a)),end=cugeo_geometry_cuda_cpp_wkb_claim_begin(v,uint64_t(b));
    if (v.states[row]==CUGEO_GEOMETRY_CUDA_NULL) {
        if (v.families[row] || v.dimensions[row]!=CUGEO_GEOMETRY_CUDA_XY || begin!=end)
            result.malformed=1;
        result.summary.axes_mask=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        return result;
    }
    if (v.row_srid) {
        srid=v.row_srid[row];
        if (srid<0 || srid>999999) { result.malformed=1;return result; }
    }
    const uint64_t start=uint64_t(a),limit=uint64_t(b);
    if (limit-start<5 || v.payload[start]>1) { result.malformed=1;return result; }
    const uint8_t order=v.payload[start];
    const WkbType header=wkb_type(u32(v.payload+start+1,order));
    if (header.status || v.families[row]!=header.family || v.dimensions[row]!=header.dimension) {
        result.malformed=1;return result;
    }
    Walk<PrivatePolicy> walk{{v.nan_points,begin,end},v.payload,start+5,limit,
                            header.dimension,uint64_t(ordinates(header.dimension))*8};
    if (!take(walk.cursor,limit,header.srid_bytes)) { result.malformed=1;return result; }
    if (!v.explicit_srid && header.srid_bytes && int32_t(u32(v.payload+start+5,order))!=srid)
        result.crs_mismatch=1;
    walk.header(start,header.family,header.dimension,header.srid_bytes,true,order);
    bool mixed=false;
    if (walk.body(header.family,order,start))
        while ((walk.leaves || walk.pending) && walk.member(order,mixed)) {}
    if (walk.state || walk.unclosed || walk.cursor!=limit || !walk.claims_valid || walk.next!=end ||
            v.states[row]!=(walk.nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY)) {
        result.malformed=1;return result;
    }
    result.summary={walk.parts,walk.empty_parts,walk.rings,walk.vertices,limit-start,
                    walk.fields,walk.fields,limit-start,
                    (1u<<(header.family-1)) |
                        (header.family==7 && walk.nonempty ? cugeo_geometry_cuda_cpp_wkb_summary::nonempty_collection : 0u),
                    1u<<header.dimension,1u<<header.dimension};
    return result;
}
__device__ inline void add_wkb_summary(cugeo_geometry_cuda_cpp_wkb_summary& a,const cugeo_geometry_cuda_cpp_wkb_summary& b) {
    a.parts+=b.parts;a.empty_parts+=b.empty_parts;a.rings+=b.rings;a.vertices+=b.vertices;
    a.fields+=b.fields;a.max_fields=a.max_fields>b.max_fields ? a.max_fields : b.max_fields;
    a.max_row_bytes=a.max_row_bytes>b.max_row_bytes ? a.max_row_bytes : b.max_row_bytes;
    a.root_facts|=b.root_facts;a.axes_mask|=b.axes_mask;a.present_axes|=b.present_axes;
}
__device__ inline void publish_wkb_summary(cugeo_geometry_cuda_cpp_wkb_summary a,cugeo_geometry_cuda_cpp_wkb_summary* out) {
    using row_t=unsigned long long;
    const auto warp=cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
    const auto sum=[&](uint64_t value) { return cooperative_groups::reduce(warp,row_t(value),cooperative_groups::plus<row_t>()); };
    a.parts=sum(a.parts);a.empty_parts=sum(a.empty_parts);a.rings=sum(a.rings);a.vertices=sum(a.vertices);a.fields=sum(a.fields);
    a.max_fields=cooperative_groups::reduce(warp,row_t(a.max_fields),cooperative_groups::greater<row_t>());
    a.max_row_bytes=cooperative_groups::reduce(warp,row_t(a.max_row_bytes),cooperative_groups::greater<row_t>());
    a.root_facts=cooperative_groups::reduce(warp,a.root_facts,cooperative_groups::bit_or<uint32_t>());
    a.axes_mask=cooperative_groups::reduce(warp,a.axes_mask,cooperative_groups::bit_or<uint32_t>());
    a.present_axes=cooperative_groups::reduce(warp,a.present_axes,cooperative_groups::bit_or<uint32_t>());
    if (warp.thread_rank()) return;
    if (a.parts) atomicAdd(reinterpret_cast<row_t*>(&out->parts),a.parts);
    if (a.empty_parts) atomicAdd(reinterpret_cast<row_t*>(&out->empty_parts),a.empty_parts);
    if (a.rings) atomicAdd(reinterpret_cast<row_t*>(&out->rings),a.rings);
    if (a.vertices) atomicAdd(reinterpret_cast<row_t*>(&out->vertices),a.vertices);
    if (a.fields) atomicAdd(reinterpret_cast<row_t*>(&out->fields),a.fields);
    if (a.max_fields) atomicMax(reinterpret_cast<row_t*>(&out->max_fields),a.max_fields);
    if (a.max_row_bytes) atomicMax(reinterpret_cast<row_t*>(&out->max_row_bytes),a.max_row_bytes);
    if (a.root_facts) atomicOr(&out->root_facts,a.root_facts);
    if (a.axes_mask) atomicOr(&out->axes_mask,a.axes_mask);
    if (a.present_axes) atomicOr(&out->present_axes,a.present_axes);
}
}
