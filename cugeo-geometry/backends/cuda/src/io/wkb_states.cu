// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the WKB row state scan, one structural walk per row that decides
// NULL / EMPTY / NONEMPTY and the row's family for every WKB family,
// GeometryCollection nested to any depth included, and validates the record
// as the decoder's structural scan and ring pass do (see
// cugeo_geometry_cuda_geometry_wkb_states_device in cuda_interop.h for the differences).
// The private policy also associates producer logical Point facts and derives
// leaf inventory without the ordinary decoder's normalization/count limits.
// Publication certifies relative byte work with that walk before allocation.
// Does not own: descriptor checks, scratch, the failure summary
// (providers/wkb_states.cpp, wkb_decode.cu) or the decoder's layouts.
#include "wkb_states.h"
#include "wkb_walk.cuh"
#include "../geometry/geometry_column.h"
#include "geometry_export.h"
#include "../device/warp_aggregate.cuh"
#include "../fragments/kernel_residency.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>
#include <cuda/std/type_traits>
#include <climits>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/device_transform.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <cub/device/device_memcpy.cuh>
#include <cuda/iterator>
#include <thrust/iterator/transform_iterator.h>
#include "../device/segments/primitives.cuh"

namespace {
namespace cg=cooperative_groups;

// An ISO collection opened since the last nonempty leaf: the output
// position and item index of its count, the count word's source offset, the
// queue level at which it completes and its byte order. Such a collection
// that completes is EMPTY: its count and members are rewound into one item.
struct OpenCollection { uint64_t position,index,source,level;uint8_t order; };
// 8 frames, 320 bytes of local memory per thread, beside the 288-byte
// traversal stack of region_union_index.cuh. Collections opened past them
// are decided by the walk's lookahead.
constexpr unsigned open_collection_frames=8;

struct ProgramPolicy:PrivatePolicy {
    static constexpr bool collapses=true;
    cugeo_geometry_cuda_cpp_wkb_item* output=nullptr;
    uint64_t source_begin=0,source_end=0;
    uint64_t position=0,capacity=UINT64_MAX,index=0,limit=UINT64_MAX;
    cugeo_geometry_cuda_cpp_export_wkb encoding{};
    bool bounded=true;
    OpenCollection frames[open_collection_frames];
    unsigned top=0;
    // A collection opened below this queue level holds the nonempty leaf a
    // lookahead found; 0 once the walk reads that leaf.
    uint64_t holds_leaf_below=0;
    // While a collection is open an item past the row's sized range is
    // dropped, not a failure: only a rewind can bring the walk back inside it,
    // and the row's final position and index checks reject any other case.
    __device__ void append(cugeo_geometry_cuda_cpp_wkb_item item,uint64_t bytes) {
        const bool room=position<=capacity && bytes<=capacity-position && index<limit;
        const bool sourced=item.source>=source_begin && item.source<=source_end && item.extent<=source_end-item.source;
        bounded=bounded && sourced && (room || top);
        item.destination=position;
        if (output && room && sourced) output[index]=item;
        if (bytes>UINT64_MAX-position || index==UINT64_MAX) bounded=false;
        else { position+=bytes;++index; }
    }
    __device__ void header(uint64_t source,uint32_t family,unsigned dimension,uint32_t srid,bool root,uint8_t order) {
        cugeo_geometry_cuda_cpp_wkb_item item{};item.source=source;item.extent=5+srid;item.operation=1;item.order=order;
        uint64_t n=0;cugeo_geometry_cuda_export_wkb::put_header(item.literal,n,family,dimension,encoding,root);
        item.length=uint8_t(n);append(item,n);
    }
    __device__ void number(uint64_t source,uint32_t value,uint8_t order) {
        cugeo_geometry_cuda_cpp_wkb_item item{};item.source=source;item.extent=4;item.operation=2;item.order=order;item.length=4;
        uint64_t n=0;cugeo_geometry_cuda_export_wkb::put_u32(item.literal,n,value,encoding.big_endian);append(item,n);
    }
    __device__ void coordinates(uint64_t source,uint64_t bytes,uint8_t order) {
        if (!bytes) return;
        cugeo_geometry_cuda_cpp_wkb_item item{};item.source=source;item.extent=bytes;item.operation=3;item.order=order;
        append(item,bytes);
    }
    __device__ bool collapsing() const { return !encoding.ewkb; }
    __device__ bool open(uint64_t source,uint64_t level,uint8_t order) {
        if (level<holds_leaf_below) return true;
        if (top==open_collection_frames) return false;
        frames[top++]={position,index,source,level,order};
        return true;
    }
    __device__ void clear() { top=0;holds_leaf_below=0; }
    __device__ void found(uint64_t lowest) { top=0;holds_leaf_below=lowest; }
    __device__ void complete(uint64_t level,uint64_t cursor) {
        while (top && frames[top-1].level==level) {
            const auto f=frames[--top];
            position=f.position;index=f.index;
            empty_collection(f.source,cursor-f.source,f.order);
        }
    }
    __device__ void empty_collection(uint64_t source,uint64_t bytes,uint8_t order) {
        cugeo_geometry_cuda_cpp_wkb_item item{};item.source=source;item.extent=bytes;item.operation=4;item.order=order;item.length=4;
        uint64_t n=0;cugeo_geometry_cuda_export_wkb::put_u32(item.literal,n,0,encoding.big_endian);append(item,n);
    }
};

// One thread per row in a warp-uniform loop (lanes past the end contribute
// identities), so the column facts reduce over full warps.
template<class Offset,bool Decode>
__global__ void scan_states(const uint8_t* payload,uint64_t payload_bytes,const Offset* offsets,
                            const uint8_t* validity,uint64_t validity_bit_offset,uint64_t rows,
                            int32_t column_srid,uint32_t flags,cugeo_geometry_cuda_cpp_wkb_status* status,
                            uint8_t* row_status,uint8_t* row_states,uint8_t* row_families,int32_t* row_srid,uint32_t kind) {
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    for (uint64_t base=uint64_t(blockIdx.x)*blockDim.x+(threadIdx.x&~31u);
         base<rows;base+=uint64_t(blockDim.x)*gridDim.x) {
        const uint64_t row=base+warp.thread_rank();
        uint32_t state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,family=0,family_bit=0,axes_bit=0;
        int32_t srid=0;bool decoded=false,srid_reported=false,nonempty=false;
        if (row<rows) do {
            const int64_t signed_start=int64_t(offsets[row]),signed_end=int64_t(offsets[row+1]);
            if (signed_start<0 || signed_end<signed_start || uint64_t(signed_end)>payload_bytes) {
                state=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS;break;
            }
            if (!valid(validity,validity_bit_offset+row)) {
                state=CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL;axes_bit=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;break;
            }
            const uint64_t start=uint64_t(signed_start),end=uint64_t(signed_end);
            if (end-start<5) break;
            const uint8_t order=payload[start];
            if (order>1) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER;break; }
            const WkbType header=wkb_type(u32(payload+start+1,order));
            if (header.status) { state=header.status;break; }
            family=header.family;
            if constexpr (Decode) {
                if (family==7 && kind!=CUGEO_GEOMETRY_CUDA_ANY) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION;break; }
                if ((kind==CUGEO_GEOMETRY_CUDA_POINT && family!=1) || (kind==CUGEO_GEOMETRY_CUDA_REGION && family==1)) {
                    state=CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED;break;
                }
            }
            Walk<cuda::std::conditional_t<Decode,DecodePolicy,OrdinaryPolicy>> walk{{},payload,start+5,end,header.dimension,uint64_t(ordinates(header.dimension))*8};
            if (!take(walk.cursor,end,header.srid_bytes)) break;
            srid=effective_srid(payload+start+5,order,header.srid_bytes,column_srid,flags);
            bool mixed=false;
            if (walk.body(family,order))
                while ((walk.leaves || walk.pending) && walk.member(order,mixed)) {}
            if (walk.state) { state=walk.state;break; }
            if (walk.cursor!=end) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES;break; }
            if (srid_mismatch(srid,column_srid,flags)) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH;srid_reported=true;break; }
            // The decoder rejects an unclosed ring in its ring pass, after
            // every structural and SRID check.
            nonempty=walk.nonempty;
            if (walk.unclosed) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED;family_bit=1u<<(family-1);
                                 axes_bit=1u<<header.dimension;break; }
            if constexpr (Decode) if (walk.nonfinite) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE;break; }
            decoded=true;family_bit=1u<<(family-1);axes_bit=1u<<header.dimension;
            state=mixed ? CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN : order ? CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN : CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN;
        } while (false);
        if (row<rows) {
            row_status[row]=uint8_t(state);
            row_states[row]=uint8_t(decoded ? (nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY) : CUGEO_GEOMETRY_CUDA_NULL);
            if (row_families) row_families[row]=uint8_t(decoded ? family : 0);
            if (row_srid) row_srid[row]=decoded || srid_reported || family_bit ? srid : 0;
        }
        // An unclosed-ring row was admitted structurally: like the decoder's
        // report, its family, axes and SRID count, but it decodes nothing.
        const bool admitted=decoded || (family_bit && state==CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED);
        const uint32_t families=cg::reduce(warp,family_bit,cg::bit_or<uint32_t>());
        const uint32_t axes=cg::reduce(warp,axes_bit |
            (admitted && family==6 && nonempty ? 16u : 0u) |
            (admitted ? axes_bit<<8 : 0u) | (admitted && family==1 ? axes_bit<<12 : 0u),cg::bit_or<uint32_t>());
        const int32_t low=cg::reduce(warp,admitted ? srid : INT32_MAX,cg::less<int32_t>());
        const int32_t high=cg::reduce(warp,admitted ? srid : INT32_MIN,cg::greater<int32_t>());
        using row_t=unsigned long long;
        const row_t point_row=cg::reduce(warp,row_t(admitted && family==1 ? row : UINT64_MAX),cg::less<row_t>());
        const row_t region_row=cg::reduce(warp,row_t(admitted && family!=1 ? row : UINT64_MAX),cg::less<row_t>());
        if (warp.thread_rank()==0) {
            if (families) atomicOr(&status->family_mask,families);
            if (axes) atomicOr(&status->dimension_facts,axes);
            if (low!=INT32_MAX) atomicMin(&status->srid_min,low);
            if (high!=INT32_MIN) atomicMax(&status->srid_max,high);
            if (point_row!=UINT64_MAX) atomicMin(reinterpret_cast<row_t*>(&status->first_point_row),point_row);
            if (region_row!=UINT64_MAX) atomicMin(reinterpret_cast<row_t*>(&status->first_region_row),region_row);
        }
    }
}

inline unsigned blocks(uint64_t n) { return static_cast<unsigned>((n+255)/256>65535 ? 65535 : (n+255)/256); }

// Root offsets and byte order determine each SRID word; this is a spatial
// record update rather than a uniform transform of a contiguous array.
__global__ void relabel_srid(cugeo_geometry_cuda_cpp_wkb_view view,int32_t srid) {
    for (uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<view.rows;
         row+=uint64_t(blockDim.x)*gridDim.x) {
        if (view.states[row]==CUGEO_GEOMETRY_CUDA_NULL) continue;
        const auto start=uint64_t(view.offsets[row]);
        const auto order=view.payload[start];
        if (!(u32(view.payload+start+1,order)&0x20000000u)) continue;
        auto* word=const_cast<uint8_t*>(view.payload)+start+5;
        for (unsigned i=0;i<4;++i)
            word[i]=uint8_t(uint32_t(srid)>>(order ? 8*i : 8*(3-i)));
    }
}

// The traversal fuses structural validation, producer-fact association and
// leaf inventory; a generic byte transform cannot supply these semantics.
__global__ void validate_private(cugeo_geometry_cuda_cpp_wkb_view v,int32_t srid,cugeo_geometry_cuda_cpp_wkb_validation* out) {
    const uint64_t first=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (v.failure && *v.failure) return;
    const uint64_t payload_bytes=v.payload_size ? *v.payload_size : v.payload_bytes;
    const uint64_t exceptions=v.nan_points_count ? *v.nan_points_count : v.nan_points_bytes/8;
    const uint64_t work=v.rows>exceptions ? v.rows : exceptions;
    cugeo_geometry_cuda_cpp_wkb_summary summary{};
    if (!first) {
        out->summary.payload_bytes=payload_bytes;
        if (!v.ends && (v.offsets[0]!=0 || v.offsets[v.rows]<0 || uint64_t(v.offsets[v.rows])!=payload_bytes))
            atomicExch(&out->malformed,1u);
    }
    for (uint64_t row=first;row<work;row+=uint64_t(gridDim.x)*blockDim.x) {
        if (row<exceptions && (v.nan_points[row]>=payload_bytes ||
                (row && v.nan_points[row-1]>=v.nan_points[row]))) atomicExch(&out->malformed,1u);
        if (row>=v.rows) continue;
        const auto facts=private_wkb_row(v,row,srid);
        if (facts.malformed) atomicExch(&out->malformed,1u);
        if (facts.crs_mismatch) atomicExch(&out->crs_mismatch,1u);
        add_wkb_summary(summary,facts.summary);
    }
    publish_wkb_summary(summary,&out->summary);
}
using Pair=cugeo_geometry_cuda_cpp_wkb_pair;
using Item=cugeo_geometry_cuda_cpp_wkb_item;
using Program=cugeo_geometry_cuda_cpp_wkb_program;
using Evidence=cugeo_geometry_cuda_cpp_wkb_evidence;
__host__ __device__ uint64_t saturated(uint64_t a,uint64_t b) { return b>UINT64_MAX-a ? UINT64_MAX : a+b; }
struct Sum {
    __host__ __device__ uint64_t operator()(uint64_t a,uint64_t b) const { return saturated(a,b); }
    __host__ __device__ Pair operator()(Pair a,Pair b) const {
        return {saturated(a.bytes,b.bytes),saturated(a.items,b.items)};
    }
};
__device__ void program_failure(Program p,uint64_t row,uint32_t code=CUGEO_GEOMETRY_CUDA_CPP_EXPORT_PAYLOAD_BOUND) {
    atomicMax(reinterpret_cast<unsigned long long*>(&p.evidence->plan.failure),
              static_cast<unsigned long long>(~((row<<8)|code)));
}
template<auto Kernel,class... Args>
int run(uint64_t n,cudaStream_t stream,uint64_t* launches,Args... args) {
    constexpr decltype(Kernel) variants[]={Kernel};
    static cugeo_geometry_cuda::fragments::KernelResidency<decltype(Kernel),1> residency(variants,256);
    typename decltype(residency)::Launch launch;
    if (const auto error=residency.launch(launch)) return error;
    launch.kernel<<<residency.grid(launch,n),256,0,stream>>>(args...);
    if (launches) ++*launches;
    return cudaGetLastError();
}
// These carry passes keep CUB's signed tile indexing local to one invocation;
// they fuse the device-only inter-chunk handoff with its prefix adjustment.
template<class T>
__global__ void save_last(T* values,uint64_t count,T* carry) {
    if (!blockIdx.x && !threadIdx.x) carry[2]=values[count-1];
}
template<class T>
__global__ void add_carry(T* values,uint64_t count,T* carry,unsigned input) {
    for (uint64_t i=cugeo_geometry_cuda::segments::thread_index();i<count;i+=cugeo_geometry_cuda::segments::thread_count()) {
        const T value=Sum{}(values[i],carry[input]);values[i]=value;
        if (i==count-1) carry[1-input]=Sum{}(value,carry[2]);
    }
}
template<class T>
int scan_program(T* values,uint64_t count,Program p,cudaStream_t stream,uint64_t* launches,uint64_t* calls) {
    if (const auto error=cudaMemsetAsync(p.carry,0,3*sizeof(Pair),stream)) return error;
    auto* carry=reinterpret_cast<T*>(p.carry);unsigned input=0;
    for (uint64_t at=0;at<count;) {
        const auto n=std::min(count-at,uint64_t(INT32_MAX));
        if (const auto error=run<save_last<T>>(1,stream,launches,values+at,n,carry)) return error;
        size_t bytes=p.scratch_bytes;
        if (const auto error=cub::DeviceScan::ExclusiveScan(p.scratch,bytes,values+at,values+at,Sum{},T{},int64_t(n),stream))
            return error;
        if (calls) ++*calls;
        if (const auto error=run<add_carry<T>>(n,stream,launches,values+at,n,carry,input)) return error;
        input=1-input;at+=n;
    }
    return 0;
}
template<bool Emit>
__global__ void program_rows(cugeo_geometry_cuda_cpp_wkb_view v,uint64_t first,uint64_t count,int32_t srid,
                            cugeo_geometry_cuda_cpp_export_wkb encoding,Program p) {
    const auto thread=cugeo_geometry_cuda::segments::thread_index();
    if (!thread) atomicOr(reinterpret_cast<unsigned long long*>(&p.evidence->completed),Emit ? 4ULL : 1ULL);
    if (atomicAdd(reinterpret_cast<unsigned long long*>(&p.evidence->plan.failure),0ULL)) return;
    for (uint64_t i=thread;i<count;i+=cugeo_geometry_cuda::segments::thread_count()) {
        if (v.failure && *v.failure) continue;
        const auto row=first+i;const int64_t a=v.offsets[row],b=v.ends ? v.ends[row] : v.offsets[row+1];
        if (a<0 || b<a || uint64_t(b)>v.payload_bytes || v.states[row]>CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            program_failure(p,i);continue;
        }
        const auto start=uint64_t(a),end=uint64_t(b);
        const auto begin=cugeo_geometry_cuda_cpp_wkb_claim_begin(v,start),last=cugeo_geometry_cuda_cpp_wkb_claim_begin(v,end);
        if (v.states[row]==CUGEO_GEOMETRY_CUDA_NULL) {
            if (v.families[row] || v.dimensions[row]!=CUGEO_GEOMETRY_CUDA_XY || begin!=last ||
                (Emit && (p.rows[i].bytes!=p.rows[i+1].bytes || p.rows[i].items!=p.rows[i+1].items)))
                program_failure(p,i);
            if constexpr (!Emit) atomicAdd(reinterpret_cast<unsigned long long*>(&p.evidence->plan.null_count),1ULL);
            continue;
        }
        if (end-start<5 || v.payload[start]>1) { program_failure(p,i);continue; }
        const auto order=v.payload[start];const auto type=wkb_type(u32(v.payload+start+1,order));
        if (type.status || type.family!=v.families[row] || type.dimension!=v.dimensions[row] ||
            type.srid_bytes>end-start-5 || (!v.explicit_srid && type.srid_bytes &&
                int32_t(u32(v.payload+start+5,order))!=(v.row_srid ? v.row_srid[row] : srid))) {
            program_failure(p,i);continue;
        }
        auto row_encoding=encoding;
        if (v.row_srid) row_encoding.srid=v.row_srid[row];
        Walk<ProgramPolicy> walk{};
        walk.exceptions=v.nan_points;walk.next=begin;walk.last=last;
        walk.payload=v.payload;walk.cursor=start+5+type.srid_bytes;walk.end=end;
        if (encoding.effective_srids) row_encoding.srid=encoding.effective_srids[i];
        walk.dimension=type.dimension;walk.stride=uint64_t(ordinates(type.dimension))*8;walk.encoding=row_encoding;
        walk.source_begin=start;walk.source_end=end;
        if constexpr (Emit) {
            walk.output=p.items;walk.position=p.rows[i].bytes;walk.capacity=p.rows[i+1].bytes;
            walk.index=p.rows[i].items;walk.limit=p.rows[i+1].items;
            if (walk.limit>p.capacity || walk.index>walk.limit) { program_failure(p,i);continue; }
        }
        walk.header(start,type.family,type.dimension,type.srid_bytes,true,order);
        bool mixed=false;
        if (walk.body(type.family,order,start)) {
            if (walk.collapsing()) walk.complete(walk.pending+walk.leaves,walk.cursor);
            while ((walk.leaves || walk.pending) && walk.member(order,mixed)) {}
        }
        if (walk.state || walk.unclosed || walk.cursor!=end || !walk.claims_valid || walk.next!=last || !walk.bounded ||
            v.states[row]!=(walk.nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY) ||
            (Emit && (walk.position!=walk.capacity || walk.index!=walk.limit))) program_failure(p,i);
        if constexpr (!Emit) {
            p.rows[i]={walk.position,walk.index};
            if (v.states[row]==CUGEO_GEOMETRY_CUDA_EMPTY) atomicAdd(reinterpret_cast<unsigned long long*>(&p.evidence->plan.empty_count),1ULL);
            atomicOr(&p.evidence->plan.type_mask,1u<<((type.family-1)*4+type.dimension));
        }
    }
}
// A copied word is byte-reversed when its source order (1 NDR, 0 XDR)
// differs from the output's.
__device__ __forceinline__ bool reversed(uint8_t order,bool big_endian) { return (order!=0)==big_endian; }
// Global prefix proof precedes all indexed emission, preventing overlapping
// row stores even when a count or prefix has been corrupted.
__global__ void prove_rows(uint64_t count,Program p) {
    const auto thread=cugeo_geometry_cuda::segments::thread_index();
    if (!thread) {
        atomicOr(reinterpret_cast<unsigned long long*>(&p.evidence->completed),2ULL);
        const auto end=p.rows[count];p.evidence->bytes=end.bytes;p.evidence->items=end.items;
        if (end.bytes>=(uint64_t(1)<<62)) program_failure(p,0,CUGEO_GEOMETRY_CUDA_CPP_EXPORT_CAPACITY);
        if (p.rows[0].bytes || p.rows[0].items || end.items>p.capacity)
            program_failure(p,0);
    }
    for (uint64_t i=thread;i<count;i+=cugeo_geometry_cuda::segments::thread_count()) {
        const auto a=p.rows[i],b=p.rows[i+1];
        if (a.bytes>b.bytes || a.items>b.items || b.items>p.capacity)
            program_failure(p,i);
    }
}
__global__ void prove_items(cugeo_geometry_cuda_cpp_wkb_view v,uint64_t first,uint64_t count,cugeo_geometry_cuda_cpp_export_wkb encoding,Program p) {
    const auto thread=cugeo_geometry_cuda::segments::thread_index();
    if (!thread) atomicOr(reinterpret_cast<unsigned long long*>(&p.evidence->completed),8ULL);
    if (atomicAdd(reinterpret_cast<unsigned long long*>(&p.evidence->plan.failure),0ULL)) return;
    for (uint64_t row=thread;row<count;row+=cugeo_geometry_cuda::segments::thread_count()) {
        if (v.states[first+row]==CUGEO_GEOMETRY_CUDA_NULL) continue;
        if (encoding.effective_srids) encoding.srid=encoding.effective_srids[row];
        else if (v.row_srid) encoding.srid=v.row_srid[first+row];
        uint64_t source=uint64_t(v.offsets[first+row]),destination=p.rows[row].bytes;
        const auto end=uint64_t(v.ends ? v.ends[first+row] : v.offsets[first+row+1]);
        uint8_t order=2;uint64_t stride=0;
        for (uint64_t i=p.rows[row].items;i<p.rows[row+1].items;++i) {
            const auto d=p.items[i];const bool root=i==p.rows[row].items;
            const uint64_t length=d.operation==3 ? d.extent : d.length;
            bool good=d.source==source && d.destination==destination && source<=end && d.extent<=end-source &&
                destination<=p.rows[row+1].bytes && length<=p.rows[row+1].bytes-destination &&
                d.reserved[0]==0 && d.reserved[1]==0 && d.reserved[2]==0 && d.reserved[3]==0;
            uint8_t literal[9]{};uint64_t n=0;
            if (good && d.operation==1 && d.extent>=5 && v.payload[source]<=1) {
                order=v.payload[source];const auto type=wkb_type(u32(v.payload+source+1,order));
                good=!type.status && d.extent==5+type.srid_bytes;
                if (good) { stride=uint64_t(ordinates(type.dimension))*8;
                    cugeo_geometry_cuda_export_wkb::put_header(literal,n,type.family,type.dimension,encoding,root); }
            } else if (good && !root && d.operation==2 && stride && d.extent==4) {
                cugeo_geometry_cuda_export_wkb::put_u32(literal,n,u32(v.payload+source,order),encoding.big_endian);
            } else if (good && !root && d.operation==3 && stride) {
                good=d.extent && d.extent%stride==0 && !d.length;
            } else if (good && !root && d.operation==4 && stride && !encoding.ewkb && d.extent>=4) {
                cugeo_geometry_cuda_export_wkb::put_u32(literal,n,0,encoding.big_endian);
            } else good=false;
            good=good && d.order==order && d.length==n;
            for (unsigned j=0;j<9;++j) good=good && d.literal[j]==literal[j];
            if (!good) { program_failure(p,row);break; }
            if (d.operation==3) { p.words[i]=d.extent/8;p.endian[i]=reversed(order,encoding.big_endian) ? d.extent/8 : 0; }
            source+=d.extent;destination+=length;
        }
        if (source!=end || destination!=p.rows[row+1].bytes) program_failure(p,row);
    }
}
__global__ void prove_words(Program p,bool big_endian) {
    const auto thread=cugeo_geometry_cuda::segments::thread_index();const auto n=p.evidence->items;
    if (!thread) {
        atomicOr(reinterpret_cast<unsigned long long*>(&p.evidence->completed),16ULL);
        p.evidence->words=p.words[p.capacity];p.evidence->endian=p.endian[p.capacity];
        if (p.words[0] || p.endian[0] || p.evidence->endian>p.evidence->words ||
            p.evidence->words>p.evidence->bytes/8) program_failure(p,0);
    }
    if (atomicAdd(reinterpret_cast<unsigned long long*>(&p.evidence->plan.failure),0ULL)) return;
    for (uint64_t i=thread;i<p.capacity;i+=cugeo_geometry_cuda::segments::thread_count()) {
        const uint64_t words=i<n && p.items[i].operation==3 ? p.items[i].extent/8 : 0;
        const uint64_t endian=words && reversed(p.items[i].order,big_endian) ? words : 0;
        if (p.words[i+1]<p.words[i] || p.endian[i+1]<p.endian[i] ||
            p.words[i+1]-p.words[i]!=words || p.endian[i+1]-p.endian[i]!=endian) program_failure(p,0);
    }
}
// Offsets and literals share the certified program's disjoint output ownership.
__global__ void write_literals(uint64_t count,Program p,Evidence e,int64_t* offsets,uint8_t* output,const Evidence* device_evidence) {
    if (device_evidence) e=*device_evidence;
    if (e.plan.failure) return;
    for (uint64_t i=cugeo_geometry_cuda::segments::thread_index();i<=count;i+=cugeo_geometry_cuda::segments::thread_count())
        offsets[i]=int64_t(p.rows[i].bytes);
    for (uint64_t i=cugeo_geometry_cuda::segments::thread_index();i<e.items;i+=cugeo_geometry_cuda::segments::thread_count()) {
        const auto d=p.items[i];
        for (unsigned j=0;j<d.length;++j) output[d.destination+j]=d.literal[j];
    }
}
// Prefix lookup distributes even a single giant span across resident GPU work;
// byte-safe loads/stores preserve odd packing and every binary64 bit pattern.
__global__ void copy_words(cugeo_geometry_cuda_cpp_wkb_view v,Program p,Evidence e,uint8_t* output,bool raw_copied,bool big_endian,const Evidence* device_evidence) {
    if (device_evidence) e=*device_evidence;
    if (e.plan.failure) return;
    const uint64_t* prefix=raw_copied ? p.endian : p.words;
    const uint64_t count=raw_copied ? e.endian : e.words;
    for (uint64_t word=cugeo_geometry_cuda::segments::thread_index();word<count;word+=cugeo_geometry_cuda::segments::thread_count()) {
        const auto i=cugeo_geometry_cuda::segments::last_at_most(prefix,e.items,word);const auto d=p.items[i];
        const auto relative=8*(word-prefix[i]);
        const auto source=bytes_le(v.payload+d.source+relative);
        const auto bits=reversed(d.order,big_endian) ? bswap64(source) : source;
        memcpy(output+d.destination+relative,&bits,8);
    }
}
struct CopySpan {
    Program p;uint64_t begin,end;
    __host__ __device__ uint64_t start(uint64_t i) const { return cuda::std::max(begin,p.words[i]); }
    __host__ __device__ uint64_t size(uint64_t i) const {
        const auto a=start(i),b=cuda::std::min(end,p.words[i+1]);return b>a ? 8*(b-a) : 0;
    }
};
struct CopySource:CopySpan {
    const uint8_t* base;
    __host__ __device__ const uint8_t* operator()(uint64_t i) const {
        return size(i) ? base+p.items[i].source+8*(start(i)-p.words[i]) : base;
    }
};
struct CopyOutput:CopySpan {
    uint8_t* base;
    __host__ __device__ uint8_t* operator()(uint64_t i) const {
        return size(i) ? base+p.items[i].destination+8*(start(i)-p.words[i]) : base;
    }
};
struct CopyBytes:CopySpan {
    __host__ __device__ uint64_t operator()(uint64_t i) const { return size(i); }
};
int copy_program(void* scratch,size_t& bytes,cugeo_geometry_cuda_cpp_wkb_view v,Program p,Evidence e,uint8_t* output,
                 uint64_t begin,uint64_t end,cudaStream_t stream) {
    const cuda::counting_iterator<uint64_t> indices{0};const CopySpan span{p,begin,end};
    return cub::DeviceMemcpy::Batched(scratch,bytes,
        thrust::make_transform_iterator(indices,CopySource{span,v.payload}),
        thrust::make_transform_iterator(indices,CopyOutput{span,output}),
        thrust::make_transform_iterator(indices,CopyBytes{span}),int64_t(e.items),stream);
}


}

extern "C" int cugeo_geometry_cuda_cpp_wkb_scan_states(const uint8_t* payload,uint64_t payload_bytes,const void* offsets,
    uint32_t offset_width,const uint8_t* validity,uint64_t validity_bit_offset,uint64_t rows,
    int32_t column_srid,uint32_t flags,cugeo_geometry_cuda_cpp_wkb_status* status,uint8_t* row_status,
    uint8_t* row_states,uint8_t* row_families,int32_t* row_srid,void* stream,uint64_t* launches,uint32_t kind) {
    if ((offset_width!=4 && offset_width!=8) || (rows && (!row_status || !row_states))) return cudaErrorInvalidValue;
    if (!rows) return 0;
    const auto s=static_cast<cudaStream_t>(stream);
    // 256 threads: a multiple of 32, as the warp-uniform loop requires.
    if (kind) {
        if (offset_width==8) scan_states<int64_t,true><<<blocks(rows),256,0,s>>>(payload,payload_bytes,static_cast<const int64_t*>(offsets),
            validity,validity_bit_offset,rows,column_srid,flags,status,row_status,row_states,row_families,row_srid,kind);
        else scan_states<int32_t,true><<<blocks(rows),256,0,s>>>(payload,payload_bytes,static_cast<const int32_t*>(offsets),
            validity,validity_bit_offset,rows,column_srid,flags,status,row_status,row_states,row_families,row_srid,kind);
    } else {
        if (offset_width==8) scan_states<int64_t,false><<<blocks(rows),256,0,s>>>(payload,payload_bytes,static_cast<const int64_t*>(offsets),
            validity,validity_bit_offset,rows,column_srid,flags,status,row_status,row_states,row_families,row_srid,kind);
        else scan_states<int32_t,false><<<blocks(rows),256,0,s>>>(payload,payload_bytes,static_cast<const int32_t*>(offsets),
            validity,validity_bit_offset,rows,column_srid,flags,status,row_status,row_states,row_families,row_srid,kind);
    }
    if (launches) ++*launches;
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_validate(cugeo_geometry_cuda_cpp_wkb_view view,int32_t srid,
    cugeo_geometry_cuda_cpp_wkb_validation* output,void* stream,uint64_t* launches) {
    const auto s=static_cast<cudaStream_t>(stream);
    auto status=cudaMemsetAsync(output,0,sizeof(*output),s);
    if (status!=cudaSuccess) return status;
    const auto work=view.rows>view.nan_points_bytes/8 ? view.rows : view.nan_points_bytes/8;
    constexpr decltype(&validate_private) variants[]={validate_private};
    static cugeo_geometry_cuda::fragments::KernelResidency<decltype(&validate_private),1> residency(variants,256);
    decltype(residency)::Launch launch;
    if (const auto error=residency.launch(launch)) return error;
    launch.kernel<<<residency.grid(launch,work),256,0,s>>>(view,srid,output);
    if (launches) ++*launches;
    return cudaGetLastError();
}


int cugeo_geometry_cuda_cpp_wkb_prepare_scratch(uint64_t rows,uint64_t capacity,uint64_t* bytes,void* stream) {
    *bytes=0;
    const auto query=[&](auto initial,uint64_t count) {
        using T=decltype(initial);
        for (const auto n:{std::min(count,uint64_t(INT32_MAX)),count%uint64_t(INT32_MAX)}) {
            if (!n) continue;
            size_t size=0;
            const auto error=cub::DeviceScan::ExclusiveScan(nullptr,size,static_cast<T*>(nullptr),
                static_cast<T*>(nullptr),Sum{},T{},int64_t(n),static_cast<cudaStream_t>(stream));
            if (error) return int(error);
            *bytes=std::max(*bytes,uint64_t(size));
        }
        return 0;
    };
    if (const auto error=query(Pair{},rows+1)) return error;
    return query(uint64_t{},capacity+1);
}
int cugeo_geometry_cuda_cpp_wkb_prepare(cugeo_geometry_cuda_cpp_wkb_view view,uint64_t first,uint64_t count,int32_t srid,
    cugeo_geometry_cuda_cpp_export_wkb encoding,Program p,void* stream,uint64_t* launches,uint64_t* primitives) {
    const auto s=static_cast<cudaStream_t>(stream);
    if (const auto error=cudaMemsetAsync(p.evidence,0,sizeof(Evidence),s)) return error;
    if (const auto error=cudaMemsetAsync(p.rows,0,(count+1)*sizeof(Pair),s)) return error;
    if (const auto error=cudaMemsetAsync(p.words,0,(p.capacity+1)*8,s)) return error;
    if (const auto error=cudaMemsetAsync(p.endian,0,(p.capacity+1)*8,s)) return error;
    if (const auto error=run<program_rows<false>>(count,s,launches,view,first,count,srid,encoding,p)) return error;
    if (const auto error=scan_program(p.rows,count+1,p,s,launches,primitives)) return error;
    if (const auto error=run<prove_rows>(count,s,launches,count,p)) return error;
    if (const auto error=run<program_rows<true>>(count,s,launches,view,first,count,srid,encoding,p)) return error;
    if (const auto error=run<prove_items>(count,s,launches,view,first,count,encoding,p)) return error;
    if (const auto error=scan_program(p.words,p.capacity+1,p,s,launches,primitives)) return error;
    if (const auto error=scan_program(p.endian,p.capacity+1,p,s,launches,primitives)) return error;
    return run<prove_words>(p.capacity,s,launches,p,encoding.big_endian!=0);
}
int cugeo_geometry_cuda_cpp_wkb_copy_scratch(Program p,Evidence e,uint64_t* bytes,void* stream) {
    size_t size=0;*bytes=0;
    if (!e.words) return 0;
    const auto error=copy_program(nullptr,size,{},p,e,nullptr,0,std::min(e.words,uint64_t(INT32_MAX/8)),
                                  static_cast<cudaStream_t>(stream));
    *bytes=size;return error;
}
int cugeo_geometry_cuda_cpp_wkb_execute(cugeo_geometry_cuda_cpp_wkb_view view,uint64_t count,Program p,Evidence e,
    int64_t* offsets,uint8_t* payload,void* scratch,uint64_t copy_bytes,bool big_endian,void* stream,
    uint64_t* launches,uint64_t* primitives) {
    const auto s=static_cast<cudaStream_t>(stream);
    if (const auto error=run<write_literals>(std::max(count+1,e.items),s,launches,count,p,e,offsets,payload,nullptr)) return error;
    if (scratch) for (uint64_t begin=0;begin<e.words;) {
        const auto end=begin+std::min(e.words-begin,uint64_t(INT32_MAX/8));size_t bytes=copy_bytes;
        if (const auto error=copy_program(scratch,bytes,view,p,e,payload,begin,end,s)) return error;
        if (primitives) ++*primitives;
        begin=end;
    }
    return run<copy_words>(scratch ? e.endian : e.words,s,launches,view,p,e,payload,scratch!=nullptr,big_endian,nullptr);
}

namespace {
__global__ void publish_program(cugeo_geometry_cuda_cpp_wkb_view view,Program p,uint64_t capacity,uint64_t* outcome) {
    auto& e=*p.evidence;
    uint64_t failure=view.failure ? *view.failure : 0;
    if (!failure && (e.plan.failure || e.completed!=31 || e.bytes>capacity)) failure=~uint64_t(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);
    outcome[0]=failure; outcome[1]=e.plan.null_count; outcome[2]=e.bytes;
    if (failure) e.plan.failure=failure;
}
}
int cugeo_geometry_cuda_cpp_wkb_execute_ordered(cugeo_geometry_cuda_cpp_wkb_view view,uint64_t count,Program p,uint64_t capacity,
    int64_t* offsets,uint8_t* payload,bool big_endian,uint64_t* outcome,void* stream,uint64_t* launches) {
    const auto s=static_cast<cudaStream_t>(stream);
    if (const auto error=run<publish_program>(1,s,launches,view,p,capacity,outcome)) return error;
    if (const auto error=run<write_literals>(std::max(count+1,p.capacity),s,launches,count,p,Evidence{},offsets,payload,p.evidence)) return error;
    return run<copy_words>(capacity/8,s,launches,view,p,Evidence{},payload,false,big_endian,p.evidence);
}

namespace {
// Duplicate maps share a byte mask; atomic word updates preserve adjacent
// row flags while fusing strict-NULL/radius guards with spatial row demand.
__device__ void demand_row(uint8_t *mask, uint64_t row) {
    if (mask)
        atomicOr(reinterpret_cast<unsigned *>(mask) + (row >> 2), 1u << ((row & 3) * 8));
}
__global__ void operand_demand(cugeo_geometry_cuda_cpp_operand_domain a, cugeo_geometry_cuda_cpp_operand_domain b, uint64_t count,
                               bool independent, const uint8_t *valid, uint8_t *am, uint8_t *bm,
                               unsigned long long *invalid,uint64_t* ak,uint64_t* bk,uint64_t base) {
    for (uint64_t i = cugeo_geometry_cuda::segments::thread_index(); i < count; i += cugeo_geometry_cuda::segments::thread_count()) {
        const auto x = a.rows ? a.rows[i] : a.first + i * a.step;
        const auto y = b.rows ? b.rows[i] : b.first + i * b.step;
        const bool pair = b.step != UINT64_MAX;
        const bool bad_a = x != UINT64_MAX && x >= a.extent;
        const bool bad_b = pair && y != UINT64_MAX && y >= b.extent;
        if (bad_a || bad_b) {
            atomicMin(invalid, static_cast<unsigned long long>((base+i) * 2 + (bad_a ? 0 : 1)));
            continue;
        }
        const bool radius = !valid || valid[i];
        const bool present_a = x != UINT64_MAX && a.states[x];
        const bool present_b = pair && y != UINT64_MAX && b.states[y];
        const bool da=radius && present_a && (independent || !pair || present_b);
        const bool db=radius && present_b && (independent || present_a);
        if (ak) ak[base+i]=x==UINT64_MAX ? UINT64_MAX : x*2+!da;
        if (bk) bk[base+i]=y==UINT64_MAX ? UINT64_MAX : y*2+!db;
        if (da) demand_row(am, x);
        if (db) demand_row(bm, y);
    }
}
} // namespace
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_demand(cugeo_geometry_cuda_cpp_operand_domain a, cugeo_geometry_cuda_cpp_operand_domain b,
                                            uint64_t count, bool independent, const uint8_t *valid,
                                            uint8_t *am, uint8_t *bm,uint64_t* ak,uint64_t* bk,uint64_t base,bool initialize,
                                            unsigned long long *invalid,
                                            void *stream, uint64_t *launches) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (initialize) {
        if (const auto error = cudaMemsetAsync(invalid, 255, 8, s)) return error;
        if (am)
            if (const auto error = cudaMemsetAsync(am, 0, (a.extent + 3) / 4 * 4, s)) return error;
        if (bm)
            if (const auto error = cudaMemsetAsync(bm, 0, (b.extent + 3) / 4 * 4, s)) return error;
    }
    if (!count) return 0;
    return run<operand_demand>(count,s,launches,a,b,count,independent,valid,am,bm,invalid,ak,bk,base);
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_sort(const uint64_t* input,uint64_t* output,
    uint64_t count,void* scratch,uint64_t* bytes,void* stream,uint64_t* primitive_calls) {
    size_t temp=*bytes;
    const auto status=cub::DeviceRadixSort::SortKeys(scratch,temp,input,output,int64_t(count),0,64,
        static_cast<cudaStream_t>(stream));
    *bytes=temp;
    if (scratch && status==cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}

namespace {
struct OperandKey {
    const uint8_t* states;
    __host__ __device__ uint64_t operator()(uint64_t row) const { return row*2+(states[row]==CUGEO_GEOMETRY_CUDA_NULL); }
};
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_select(cugeo_geometry_cuda_cpp_wkb_view view,const uint8_t* selected,
    uint64_t* keys,uint64_t* count,void* scratch,uint64_t* bytes,void* stream,uint64_t* primitive_calls) {
    const auto input=thrust::make_transform_iterator(thrust::make_counting_iterator<uint64_t>(0),
        OperandKey{view.states});
    size_t temp=*bytes;
    const auto status=cub::DeviceSelect::Flagged(scratch,temp,input,selected,keys,count,int64_t(view.rows),
        static_cast<cudaStream_t>(stream));
    *bytes=temp;
    if (scratch && status==cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}

namespace {
struct Demanded {
    __host__ __device__ uint64_t operator()(uint8_t value) const { return value!=0; }
};
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_selected(const uint8_t* selected,uint64_t rows,uint64_t* count,
    void* scratch,uint64_t* bytes,void* stream,uint64_t* primitive_calls) {
    size_t temp=*bytes;
    const auto status=cub::DeviceReduce::Sum(scratch,temp,thrust::make_transform_iterator(selected,Demanded{}),
        count,int64_t(rows),static_cast<cudaStream_t>(stream));
    *bytes=temp;
    if (scratch && status==cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}

namespace {
// The host cannot address compact metadata without downloading the source map.
__global__ void operand_value(const uint8_t* values,cugeo_geometry_cuda::geometry::OperandRows rows,
    uint64_t row,uint8_t* output,uint32_t width) {
    if (threadIdx.x<width) output[threadIdx.x]=values[rows.slot(row)*width+threadIdx.x];
}
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_value(const uint8_t* values,const uint64_t* keys,
    uint64_t count,uint64_t row,uint8_t* output,void* stream,uint64_t* launches,uint32_t width) {
    if (!width || width>32) return cudaErrorInvalidValue;
    operand_value<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(values,{keys,count},row,output,width);
    if (launches) ++*launches;
    return cudaGetLastError();
}

namespace {
struct RemapOperand {
    cugeo_geometry_cuda::geometry::OperandRows map;
    __host__ __device__ uint64_t operator()(uint64_t row) const {
        return row==UINT64_MAX ? row : map.slot(row);
    }
};
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_remap(uint64_t* rows,uint64_t count,const uint64_t* keys,
    uint64_t key_count,void* stream,uint64_t* primitive_calls) {
    if (!keys || !count) return 0;
    const auto status=cub::DeviceTransform::Transform(rows,rows,int64_t(count),
        RemapOperand{{keys,key_count}},static_cast<cudaStream_t>(stream));
    if (status==cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_relabel_srid(cugeo_geometry_cuda_cpp_wkb_view view,int32_t srid,
    void* stream,uint64_t* launches) {
    if (!view.rows) return cudaSuccess;
    return run<relabel_srid>(view.rows,static_cast<cudaStream_t>(stream),launches,view,srid);
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_relabel_ready() {
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes,relabel_srid);
}

namespace {
__global__ void import_wkb_facts(cugeo_geometry_cuda_cpp_wkb_view view,const void* offsets,uint32_t width,
    const uint8_t* status,uint64_t* failure) {
    for (uint64_t i=cugeo_geometry_cuda::segments::thread_index();i<=view.rows;i+=cugeo_geometry_cuda::segments::thread_count()) {
        const int64_t position=width==8 ? static_cast<const int64_t*>(offsets)[i] : static_cast<const int32_t*>(offsets)[i];
        const_cast<int64_t*>(view.offsets)[i]=position;
        if (i==view.rows) continue;
        const_cast<uint8_t*>(view.dimensions)[i]=CUGEO_GEOMETRY_CUDA_XY;
        if (status[i]>=CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE) {
            uint64_t code=CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_ROW_BASE+status[i];
            if (status[i]==CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED) {
                const auto order=view.payload[position];
                code=CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_FAMILY_BASE+wkb_type(u32(view.payload+position+1,order)).family;
            }
            atomicMax(reinterpret_cast<unsigned long long*>(failure),~((i<<8)|code));
        } else if (view.states[i]!=CUGEO_GEOMETRY_CUDA_NULL) {
            const auto order=view.payload[position];
            const auto header=wkb_type(u32(view.payload+position+1,order));
            const_cast<uint8_t*>(view.dimensions)[i]=uint8_t(header.dimension);
        }
    }
}
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_import_facts(cugeo_geometry_cuda_cpp_wkb_view view,const void* offsets,
    uint32_t width,const uint8_t* status,uint64_t* failure,void* stream,uint64_t* launches) {
    const auto s=static_cast<cudaStream_t>(stream);
    if (!view.rows) return cudaMemsetAsync(const_cast<int64_t*>(view.offsets),0,8,s);
    return run<import_wkb_facts>(view.rows+1,s,launches,view,offsets,width,status,failure);
}
