// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wkb_decode.h"
#include "wkb_states.h"
#include "wkb_walk.cuh"
#include "../primitives/cccl_policy.cuh"
#include "../device/warp_aggregate.cuh"
#include "../fragments/kernel_residency.cuh"
#include "../geometry/region_layout.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/device/device_memcpy.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <climits>
#include <cmath>
#include <type_traits>

namespace {
namespace cg=cooperative_groups;
constexpr uint64_t ring_offset_mask=(uint64_t(1)<<CUGEO_GEOMETRY_CUDA_CPP_WKB_RING_OFFSET_BITS)-1;
constexpr uint8_t first_failure=CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE;

__device__ __forceinline__ void store(double* coordinates,uint64_t vertex,double x,double y,double z,double m) {
    auto* out=reinterpret_cast<double2*>(coordinates+4*vertex);
    out[0]=make_double2(x,y);out[1]=make_double2(z,m);
}
// Loads the Z/M ordinates that follow XY at `offset` (zero when absent).
__device__ __forceinline__ void load_zm(const uint8_t* payload,uint64_t payload_bytes,uint64_t offset,
                                        uint8_t order,unsigned dimension,double& z,double& m) {
    z=0.0;m=0.0;
    if (dimension==CUGEO_GEOMETRY_CUDA_XYZM) {
        uint64_t zb,mb;load_pair(payload,payload_bytes,offset+16,order,zb,mb);z=as_double(zb);m=as_double(mb);
    } else if (dimension==CUGEO_GEOMETRY_CUDA_XYZ) z=f64(payload+offset+16,order);
    else if (dimension==CUGEO_GEOMETRY_CUDA_XYM) m=f64(payload+offset+16,order);
}
__device__ __forceinline__ bool ring_closed(const uint8_t* payload,uint64_t payload_bytes,uint64_t cursor,
                                            uint32_t count,uint8_t order,unsigned dimension) {
    uint64_t fx,fy,lx,ly;
    load_pair(payload,payload_bytes,cursor,order,fx,fy);
    load_pair(payload,payload_bytes,cursor+uint64_t(count-1)*ordinates(dimension)*8,order,lx,ly);
    return wkb_same_xy(fx,fy,lx,ly);
}
// Private inputs have already passed the lossless authority. A claim changes
// occupancy before counts are scanned; nonfinite coordinates remain operands.
template<bool Private>
__device__ unsigned point_class(const uint8_t* payload,uint64_t first,uint8_t order,
                                unsigned dimension,uint64_t header,cugeo_geometry_cuda_cpp_wkb_view authority) {
    if constexpr (!Private) return classify_point(payload,first,order,dimension);
    const auto claim=cugeo_geometry_cuda_cpp_wkb_claim_begin(authority,header);
    const bool named=claim<authority.nan_points_bytes/8 && authority.nan_points[claim]==header;
    return !named && isnan(f64(payload+first,order)) && isnan(f64(payload+first+8,order)) ? 1u : 0u;
}
// Structural validation, one thread per row. Region rows also produce their
// {parts,rings,vertices} contribution: one part per Multi member, an EMPTY
// member a part with no ring. The walk visits only the per-ring and
// per-member headers (and MultiPoint member ordinates, to classify them as
// EMPTY, finite or not); ring payloads are skipped with 64-bit arithmetic. Kind is the
// requested decode kind: CUGEO_GEOMETRY_CUDA_POINT accepts only Point, CUGEO_GEOMETRY_CUDA_REGION only the
// region families; CUGEO_GEOMETRY_CUDA_ANY accepts both, writes counts like CUGEO_GEOMETRY_CUDA_REGION (a
// nonempty Point row contributes {1,1,1}, its region-layout image, used only
// when the column also holds region rows) and reports only the families of decoded
// rows, so the host can choose the layout from the one family mask the scan
// already produces. CUGEO_GEOMETRY_CUDA_ANY also admits a GeometryCollection row after the
// shared structural walk, with no counts: a column holding one is published
// as WKB storage (carrier_rows below), never in the region layout. Every row is independent; the column facts are OR/min/
// max-reduced across the full warp before one atomic per fact. The row loop is
// warp-uniform (every lane iterates over the same row bases; lanes past the
// end contribute identities), so the reductions are reached by all 32 lanes
// however early each row's walk stopped. The block size is a multiple of 32.
template<class Offset,unsigned Kind,bool Private=false>
__global__ void scan_rows(const uint8_t* payload,uint64_t payload_bytes,
                          const Offset* offsets,const uint8_t* validity,
                          uint64_t validity_bit_offset,uint64_t rows,int32_t column_srid,uint32_t flags,
                          cugeo_geometry_cuda_cpp_wkb_counts* counts,cugeo_geometry_cuda_cpp_wkb_status* status,
                          uint8_t* row_status,int32_t* row_srid,
                          cugeo_geometry_cuda_cpp_wkb_view authority={},const uint8_t* selected=nullptr,uint64_t* empty_parts=nullptr,
                          cugeo_geometry_cuda_cpp_wkb_operand_domain domain={},uint64_t* selected_rows=nullptr,
                          cugeo_geometry_cuda_cpp_wkb_counts* total=nullptr) {
    constexpr bool Region=Kind!=CUGEO_GEOMETRY_CUDA_POINT;
    const auto warp=cugeo_geometry_cuda::warp::full_warp();
    for (uint64_t base=uint64_t(blockIdx.x)*blockDim.x+(threadIdx.x&~31u);
         base<rows;base+=uint64_t(blockDim.x)*gridDim.x) {
        const uint64_t row=base+warp.thread_rank();const bool live=row<rows;
        cugeo_geometry_cuda_cpp_wkb_counts result{0,0,0};
        uint32_t state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,family=0,family_bit=0,axes_bit=0;
        int32_t srid=0;bool decoded=false,srid_reported=false,unclosed=false;
        uint64_t empty=0;
        if (live) do {
            const auto key = domain.keys ? domain.keys[row] : row * 2;
            const auto source_row = key >> 1;
            if constexpr (Private) {
                if (domain.keys && ((key & 1) ||
                    (row && (domain.keys[row - 1] >> 1) == source_row))) {
                    state=CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL;axes_bit=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;break;
                }
            }
            const int64_t signed_start=int64_t(offsets[source_row]),signed_end=int64_t(offsets[source_row+1]);
            if (signed_start<0 || signed_end<signed_start || uint64_t(signed_end)>payload_bytes) {
                state=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS; break;
            }
            if ((Private && ((selected && !selected[row]) || authority.states[source_row]==CUGEO_GEOMETRY_CUDA_NULL)) ||
                (!Private && !valid(validity,validity_bit_offset+row))) {
                // A NULL row is XY and has no family: it never widens the
                // observed family set a caller checks against a declaration.
                state=CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL;axes_bit=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
                break;
            }
            const uint64_t start=uint64_t(signed_start),end=uint64_t(signed_end);
            if (end-start<5) break;
            uint64_t cursor=start; const uint8_t order=payload[cursor++];
            if (order>1) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER; break; }
            const WkbType header=wkb_type(u32(payload+cursor,order)); cursor+=4;
            if (header.status) { state=header.status; break; }
            family=header.family;
            if (family==7 && (Private || Kind!=CUGEO_GEOMETRY_CUDA_ANY)) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION; break; }
            if ((Kind==CUGEO_GEOMETRY_CUDA_POINT && family!=1) || (Kind==CUGEO_GEOMETRY_CUDA_REGION && family==1)) {
                state=CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED; break;
            }
            if (!take(cursor,end,header.srid_bytes)) break;
            srid=effective_srid(payload+start+5,order,header.srid_bytes,column_srid,flags);
            const bool mismatch=srid_mismatch(srid,column_srid,flags);
            const uint64_t stride=uint64_t(ordinates(header.dimension))*8;
            bool mixed=false;
            if (family==1) {
                // Ordinary decoding validates Point finiteness in the copy pass.
                // Private occupancy uses validated sparse Point claims.
                if (!take(cursor,end,stride)) break;
                if (cursor!=end) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES; break; }
                if (mismatch) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH;srid_reported=true; break; }
                // A Point classified nonempty contributes one single-vertex part;
                // private sparse claims participate in this sizing decision.
                if (Kind==CUGEO_GEOMETRY_CUDA_ANY && point_class<Private>(payload,cursor-stride,order,header.dimension,start,authority)==0)
                    result={1,1,1};
            } else if (family==7) {
                if constexpr (Kind==CUGEO_GEOMETRY_CUDA_ANY && !Private) {
                    Walk<OrdinaryPolicy> walk{{},payload,cursor,end,header.dimension,stride};
                    if (walk.body(family,order))
                        while ((walk.leaves || walk.pending) && walk.member(order,mixed)) {}
                    if (walk.state) { state=walk.state; break; }
                    if (walk.cursor!=end) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES; break; }
                    if (mismatch) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH;srid_reported=true; break; }
                }
            } else {
                if (!take(cursor,end,4)) break;
                const uint32_t primary=u32(payload+cursor-4,order);
                if (count_overflow(primary)) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW; break; }
                uint64_t parts=0,rings=0,vertices=0;bool bad=false,nonfinite=false;
                if (family==2) {
                    if (!Private && primary==1) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS; break; }
                    if (uint64_t(primary)>(end-cursor)/stride) break;
                    cursor+=uint64_t(primary)*stride;
                    if (primary) { parts=1;rings=1;vertices=primary; }
                } else {
                    // Polygon: the record itself is the one member. Multi:
                    // each member repeats a header of the member family.
                    const uint32_t members=family==3 ? 1u : primary;
                    const uint32_t member_family=family==3 ? 3u : family-3u;
                    for (uint32_t member=0;member<members && !bad;++member) {
                        uint8_t member_order=order;uint32_t count=primary;
                        if (family!=3) {
                            if (end-cursor<5) { bad=true; break; }
                            member_order=payload[cursor];
                            if (member_order>1) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER; bad=true; break; }
                            const WkbType child=wkb_type(u32(payload+cursor+1,member_order));
                            if (child.status) { state=child.status; bad=true; break; }
                            if (child.family!=member_family) {
                                state=CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH; bad=true; break;
                            }
                            if (!Private && child.srid_bytes) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID; bad=true; break; }
                            if (child.dimension!=header.dimension) {
                                state=CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH; bad=true; break;
                            }
                            mixed=mixed || member_order!=order;
                            const auto member_header=cursor;
                            cursor+=5+child.srid_bytes;
                            if (member_family==1) {
                                if (!take(cursor,end,stride)) { bad=true; break; }
                                const unsigned point=point_class<Private>(payload,cursor-stride,member_order,header.dimension,member_header,authority);
                                nonfinite=nonfinite || point==2;
                                if constexpr (Private) empty+=point==1;
                                ++parts;
                                if (!point) { ++rings;++vertices; }
                                continue;
                            }
                            if (!take(cursor,end,4)) { bad=true; break; }
                            count=u32(payload+cursor-4,member_order);
                            if (count_overflow(count)) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW; bad=true; break; }
                            if (member_family==2) {
                                if (!Private && count==1) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS; bad=true; break; }
                                if (uint64_t(count)>(end-cursor)/stride) { bad=true; break; }
                                cursor+=uint64_t(count)*stride;
                                ++parts;
                                if constexpr (Private) empty+=count==0;
                                if (count) {
                                    if (vertices>UINT64_MAX-count) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW; bad=true; break; }
                                    ++rings;vertices+=count;
                                }
                                continue;
                            }
                        } else cursor=start+9+header.srid_bytes;
                        // A Polygon (the record or a MultiPolygon member) of count rings:
                        // an EMPTY Polygon row holds no part, an EMPTY member a ringless one.
                        if (count || family==6) ++parts;
                        if constexpr (Private) empty+=family==6 && count==0;
                        if (rings>UINT64_MAX-count) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW; bad=true; break; }
                        rings+=count;
                        for (uint32_t ring=0;ring<count;++ring) {
                            if (!take(cursor,end,4)) { bad=true; break; }
                            const uint32_t n=u32(payload+cursor-4,member_order);
                            if (count_overflow(n)) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW; bad=true; break; }
                            if (n<4) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS; bad=true; break; }
                            if (uint64_t(n)>(end-cursor)/stride) { bad=true; break; }
                            if constexpr (Private)
                                unclosed=unclosed || !ring_closed(payload,payload_bytes,cursor,n,member_order,header.dimension);
                            cursor+=uint64_t(n)*stride;
                            if (vertices>UINT64_MAX-n) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW; bad=true; break; }
                            vertices+=n;
                        }
                    }
                }
                if (bad) break;
                if (cursor!=end) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES; break; }
                if (mismatch) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH;srid_reported=true; break; }
                if (nonfinite) { state=CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE; break; }
                result={parts,rings,vertices};
                if (family==6 && vertices) axes_bit=16u;
            }
            decoded=true;family_bit=1u<<(family-1);axes_bit|=1u<<header.dimension;
            state=unclosed ? CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED :
                mixed ? CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN : order ? CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN : CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN;
        } while (false);
        if (live) {
            row_status[row]=uint8_t(state);
            if (row_srid) row_srid[row]=decoded || srid_reported ? srid : 0;
            if (Region && counts) counts[row]=decoded ? result : cugeo_geometry_cuda_cpp_wkb_counts{0,0,0};
        }
        const uint32_t families=cg::reduce(warp,family_bit,cg::bit_or<uint32_t>());
        const uint32_t dimension_bit=axes_bit&15u;
        const uint32_t axes=cg::reduce(warp,axes_bit | (decoded ? dimension_bit<<8 : 0u) |
            (decoded && family==1 ? dimension_bit<<12 : 0u),cg::bit_or<uint32_t>());
        const int32_t low=cg::reduce(warp,decoded ? srid : INT32_MAX,cg::less<int32_t>());
        const int32_t high=cg::reduce(warp,decoded ? srid : INT32_MIN,cg::greater<int32_t>());
        using row_t=unsigned long long;
        const auto source_row=domain.keys && live ? domain.keys[row] >> 1 : row;
        const row_t point_row=cg::reduce(warp,row_t(decoded && family==1 ? source_row : UINT64_MAX),cg::less<row_t>());
        const row_t region_row=cg::reduce(warp,row_t(decoded && family!=1 ? source_row : UINT64_MAX),cg::less<row_t>());
        if constexpr (Private) {
            if (total) {
                const auto parts=cg::reduce(warp,row_t(decoded ? result.parts : 0),cg::plus<row_t>());
                const auto rings=cg::reduce(warp,row_t(decoded ? result.rings : 0),cg::plus<row_t>());
                const auto vertices=cg::reduce(warp,row_t(decoded ? result.vertices : 0),cg::plus<row_t>());
                if (warp.thread_rank()==0) {
                    atomicAdd(reinterpret_cast<row_t*>(&total->parts),parts);
                    atomicAdd(reinterpret_cast<row_t*>(&total->rings),rings);
                    atomicAdd(reinterpret_cast<row_t*>(&total->vertices),vertices);
                }
            }
            const row_t selected_count=cg::reduce(warp,row_t(live && selected && selected[row]),cg::plus<row_t>());
            if (warp.thread_rank()==0 && selected_count) atomicAdd(reinterpret_cast<row_t*>(selected_rows),selected_count);
            const row_t empties=cg::reduce(warp,row_t(decoded ? empty : 0),cg::plus<row_t>());
            if (warp.thread_rank()==0 && empties) atomicAdd(reinterpret_cast<row_t*>(empty_parts),empties);
        }
        if (warp.thread_rank()==0) {
            if (families) atomicOr(&status->family_mask,families);
            if (axes) atomicOr(&status->dimension_facts,axes);
            if (low!=INT32_MAX) atomicMin(&status->srid_min,low);
            if (high!=INT32_MIN) atomicMax(&status->srid_max,high);
            if (point_row!=UINT64_MAX) atomicMin(reinterpret_cast<row_t*>(&status->first_point_row),point_row);
            if (region_row!=UINT64_MAX) atomicMin(reinterpret_cast<row_t*>(&status->first_region_row),region_row);
        }
    }
    if (Region && counts && blockIdx.x==0 && threadIdx.x==0) counts[rows]={0,0,0};
}

__global__ void init_status(cugeo_geometry_cuda_cpp_wkb_status* status) {
    *status={0,0,INT32_MAX,INT32_MIN,UINT64_MAX,UINT64_MAX};
}

__device__ __forceinline__ bool decoded(uint8_t status) {
    return status!=CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL && status<first_failure;
}

template<class Offset,bool Private=false>
__global__ void decode_points(const uint8_t* payload,uint64_t payload_bytes,const Offset* offsets,
                              uint64_t rows,double* coordinates,uint8_t* states,uint8_t* dimensions,
                              uint8_t* row_status,bool project_xy,cugeo_geometry_cuda_cpp_wkb_view authority={},
                              cugeo_geometry_cuda_cpp_wkb_operand_domain domain={},const uint8_t* selected=nullptr) {
    for (uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
         row<rows;row+=uint64_t(blockDim.x)*gridDim.x) {
        const auto key=domain.keys ? domain.keys[row] : row*2;
        const auto source_row=key>>1;
        // Without a scan, a certified record decodes when demanded once and present.
        const uint8_t status=source_row>=authority.rows && domain.keys ? CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL :
            row_status ? row_status[domain.source_status ? source_row : row] :
            (key&1) || (domain.keys && row && (domain.keys[row-1]>>1)==source_row) ||
            (selected && !selected[row]) || authority.states[source_row]==CUGEO_GEOMETRY_CUDA_NULL ? CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL : CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN;
        if (!decoded(status)) {
            store(coordinates,row,0,0,0,0);states[row]=CUGEO_GEOMETRY_CUDA_NULL;dimensions[row]=CUGEO_GEOMETRY_CUDA_XY;continue;
        }
        const uint64_t start=uint64_t(offsets[source_row]); const uint8_t order=payload[start];
        const WkbType header=wkb_type(u32(payload+start+1,order));
        const uint64_t first=start+5+header.srid_bytes;
        dimensions[row]=uint8_t(project_xy ? unsigned(CUGEO_GEOMETRY_CUDA_XY) : header.dimension);
        uint64_t x_bits,y_bits; load_pair(payload,payload_bytes,first,order,x_bits,y_bits);
        const double x=as_double(x_bits),y=as_double(y_bits);
        if constexpr (Private) {
            double z=0.0,m=0.0;
            load_zm(payload,payload_bytes,first,order,header.dimension,z,m);
            store(coordinates,row,x,y,z,m);states[row]=authority.states[source_row];
        } else if (classify_point(payload,first,order,header.dimension)==1) {
            states[row]=CUGEO_GEOMETRY_CUDA_EMPTY;store(coordinates,row,0,0,0,0);
        } else {
            double z=0.0,m=0.0;
            if (!project_xy) load_zm(payload,payload_bytes,first,order,header.dimension,z,m);
            store(coordinates,row,x,y,z,m);states[row]=CUGEO_GEOMETRY_CUDA_NONEMPTY;
        }
    }
}

// Packs a ring's first-ordinate payload offset, dimension and byte order.
__device__ __forceinline__ uint64_t ring_source(uint64_t offset,unsigned dimension,uint8_t order) {
    return offset|(uint64_t(dimension)<<CUGEO_GEOMETRY_CUDA_CPP_WKB_RING_OFFSET_BITS)|(uint64_t(order)<<63);
}
__device__ __forceinline__ void emit_ring(const uint8_t* payload,uint64_t payload_bytes,uint64_t cursor,
                                          uint32_t count,uint8_t order,unsigned dimension,bool closed,
                                          uint64_t ring,uint64_t vertex,uint64_t* ring_coordinates,
                                          uint64_t* ring_sources,uint8_t& status) {
    ring_coordinates[ring]=vertex;ring_sources[ring]=ring_source(cursor,dimension,order);
    if (closed && !ring_closed(payload,payload_bytes,cursor,count,order,dimension))
        status=CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED;
}

// Row pass: per-row metadata, part/ring offsets and one source per ring. Its
// cost is proportional to rings and MultiPoint members, not vertices. Rows the
// structural scan rejected own no parts and are laid out like NULL rows.
template<class Offset,bool Private=false>
__global__ void emit_rings(const uint8_t* payload,uint64_t payload_bytes,const Offset* offsets,
                           uint64_t rows,const cugeo_geometry_cuda_cpp_wkb_counts* counts,uint8_t* states,uint8_t* dimensions,
                           uint8_t* families,uint64_t* row_parts,uint64_t* part_rings,uint64_t parts,
                           uint64_t* ring_coordinates,uint64_t rings,uint64_t vertices,
                           uint64_t* ring_sources,uint8_t* row_status,bool project_xy,
                           uint8_t null_family,cugeo_geometry_cuda_cpp_wkb_view authority={},
                           cugeo_geometry_cuda_cpp_wkb_operand_domain domain={},
                           const uint8_t* original_families=nullptr,uint8_t* source_families=nullptr) {
    for (uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
         row<rows;row+=uint64_t(blockDim.x)*gridDim.x) {
        const auto source_row=domain.keys ? domain.keys[row] >> 1 : row;
        const auto at=domain.source_status ? (source_row<authority.rows ? source_row : authority.rows) : row;
        const cugeo_geometry_cuda_cpp_wkb_counts base=counts[at];
        row_parts[row]=base.parts;
        if (source_families) source_families[row]=0;
        uint8_t status=source_row>=authority.rows && domain.keys ? CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL : row_status[at];
        if (!decoded(status)) { states[row]=CUGEO_GEOMETRY_CUDA_NULL;families[row]=null_family;dimensions[row]=CUGEO_GEOMETRY_CUDA_XY;continue; }
        const uint64_t start=uint64_t(offsets[source_row]); const uint8_t order=payload[start];
        const WkbType header=wkb_type(u32(payload+start+1,order));
        const unsigned dimension=header.dimension;const uint64_t stride=uint64_t(ordinates(dimension))*8;
        families[row]=uint8_t(header.family);
        if (source_families) source_families[row]=original_families[source_row];
        dimensions[row]=uint8_t(project_xy ? unsigned(CUGEO_GEOMETRY_CUDA_XY) : dimension);
        states[row]=Private ? authority.states[source_row] :
            cugeo_geometry_cuda::geometry::occupancy_state(counts[row+1].vertices-base.vertices);
        if (header.family==1) {
            // A Point among region rows (CUGEO_GEOMETRY_CUDA_ANY over a mixed column): one
            // part, one single-vertex sequence, exactly when the structural
            // scan counted it nonempty. The vertex pass copies its XYZM; a
            // Point with nonfinite XY fails here only in ordinary decoding.
            const uint64_t first=start+5+header.srid_bytes;
            if (states[row]==CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                part_rings[base.parts]=base.rings;ring_coordinates[base.rings]=base.vertices;
                ring_sources[base.rings]=ring_source(first,dimension,order);
            } else if (!Private && classify_point(payload,first,order,dimension)!=1) {
                row_status[row]=CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE;
            }
            continue;
        }
        uint64_t part=base.parts,ring=base.rings,vertex=base.vertices,cursor=start+9+header.srid_bytes;
        const uint32_t count=u32(payload+cursor-4,order);
        switch (header.family) {
        case 2:
            if (count) {
                part_rings[part]=ring;
                emit_ring(payload,payload_bytes,cursor,count,order,dimension,false,ring,vertex,
                          ring_coordinates,ring_sources,status);
            }
            break;
        case 3:
            if (count) part_rings[part]=ring;
            for (uint32_t r=0;r<count;++r) {
                const uint32_t n=u32(payload+cursor,order);cursor+=4;
                emit_ring(payload,payload_bytes,cursor,n,order,dimension,!Private,ring++,vertex,
                          ring_coordinates,ring_sources,status);
                cursor+=uint64_t(n)*stride;vertex+=n;
            }
            break;
        case 4:
            // One part per member: a single-vertex sequence, or none when EMPTY.
            for (uint32_t p=0;p<count;++p) {
                const uint64_t member_header=cursor;
                const uint8_t member_order=payload[cursor];
                const auto srid_bytes=Private ? wkb_type(u32(payload+cursor+1,member_order)).srid_bytes : 0;
                cursor+=5+srid_bytes;
                part_rings[part++]=ring;
                if (point_class<Private>(payload,cursor,member_order,dimension,member_header,authority)==0) {
                    ring_coordinates[ring]=vertex++;
                    ring_sources[ring++]=ring_source(cursor,dimension,member_order);
                }
                cursor+=stride;
            }
            break;
        case 5:
            for (uint32_t p=0;p<count;++p) {
                const uint8_t member_order=payload[cursor];
                const auto srid_bytes=Private ? wkb_type(u32(payload+cursor+1,member_order)).srid_bytes : 0;
                cursor+=5+srid_bytes;
                const uint32_t n=u32(payload+cursor,member_order);cursor+=4;
                part_rings[part++]=ring;
                if (n) emit_ring(payload,payload_bytes,cursor,n,member_order,dimension,false,ring++,vertex,
                                 ring_coordinates,ring_sources,status);
                cursor+=uint64_t(n)*stride;vertex+=n;
            }
            break;
        default:
            for (uint32_t p=0;p<count;++p) {
                const uint8_t member_order=payload[cursor];
                const auto srid_bytes=Private ? wkb_type(u32(payload+cursor+1,member_order)).srid_bytes : 0;
                cursor+=5+srid_bytes;
                const uint32_t nrings=u32(payload+cursor,member_order);cursor+=4;
                part_rings[part++]=ring;
                for (uint32_t r=0;r<nrings;++r) {
                    const uint32_t n=u32(payload+cursor,member_order);cursor+=4;
                    emit_ring(payload,payload_bytes,cursor,n,member_order,dimension,!Private,ring++,vertex,
                              ring_coordinates,ring_sources,status);
                    cursor+=uint64_t(n)*stride;vertex+=n;
                }
            }
        }
        if (status!=row_status[at]) row_status[at]=status;
    }
    if (blockIdx.x==0 && threadIdx.x==0) {
        row_parts[rows]=parts;part_rings[parts]=rings;ring_coordinates[rings]=vertices;
    }
}

// Largest index in [0,count) whose value is <= key; values[0] <= key holds.
template<class Load>
__device__ __forceinline__ uint64_t last_at_or_below(uint64_t count,uint64_t key,Load load) {
    uint64_t lo=0,hi=count;
    while (hi-lo>1) { const uint64_t mid=lo+(hi-lo)/2; if (load(mid)<=key) lo=mid; else hi=mid; }
    return lo;
}

// Vertex pass. Each warp owns 32 consecutive output vertices per iteration:
// lane 0 locates the first vertex's ring by binary search, and every lane
// walks forward from it (at most 31 steps, one per single-vertex Point or
// MultiPoint ring, and usually none). The loop bound is warp-uniform and the only
// collective is a full-mask shuffle executed by all 32 lanes. Ordinary
// decoding marks a nonfinite XY row (a same-value store shared by every such vertex of the row);
// a row already rejected by ring closure keeps that earlier status.
template<bool Private=false>
__global__ void copy_vertices(const uint8_t* payload,uint64_t payload_bytes,
                              const cugeo_geometry_cuda_cpp_wkb_counts* counts,uint64_t rows,
                              const uint64_t* ring_coordinates,const uint64_t* ring_sources,
                              uint64_t rings,uint64_t vertices,double* coordinates,uint8_t* row_status,
                              bool project_xy) {
    const unsigned lane=threadIdx.x&31u;
    const uint64_t warp=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)>>5;
    const uint64_t warps=(uint64_t(gridDim.x)*blockDim.x)>>5;
    for (uint64_t base=warp*32;base<vertices;base+=warps*32) {
        uint64_t ring=0;
        if (!lane) ring=last_at_or_below(rings,base,[&](uint64_t i) { return ring_coordinates[i]; });
        ring=__shfl_sync(0xffffffffu,ring,0);
        const uint64_t vertex=base+lane;
        if (vertex>=vertices) continue;
        while (ring_coordinates[ring+1]<=vertex) ++ring;
        const uint64_t source=ring_sources[ring];
        const unsigned dimension=unsigned((source>>CUGEO_GEOMETRY_CUDA_CPP_WKB_RING_OFFSET_BITS)&3u);
        const uint8_t order=uint8_t(source>>63);
        const uint64_t offset=(source&ring_offset_mask)+
            (vertex-ring_coordinates[ring])*uint64_t(ordinates(dimension))*8;
        uint64_t x_bits,y_bits; load_pair(payload,payload_bytes,offset,order,x_bits,y_bits);
        const double x=as_double(x_bits),y=as_double(y_bits);
        double z=0.0,m=0.0;
        if (!project_xy) load_zm(payload,payload_bytes,offset,order,dimension,z,m);
        if (!Private && (!isfinite(x) || !isfinite(y))) {
            const uint64_t row=last_at_or_below(rows,ring,[&](uint64_t i) { return counts[i].rings; });
            if (row_status[row]<first_failure) row_status[row]=CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE;
        }
        store(coordinates,vertex,x,y,z,m);
    }
}

// One thread per 32 rows, so each output word is written whole.
__global__ void admitted_validity(const uint8_t* validity,uint64_t validity_bit_offset,const uint8_t* row_status,
                                  uint64_t rows,uint32_t admitted,uint32_t* words) {
    const uint64_t count=(rows+31)/32;
    for (uint64_t word=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
         word<count;word+=uint64_t(blockDim.x)*gridDim.x) {
        uint32_t bits=0;
        const uint64_t first=word*32,end=rows-first<32 ? rows : first+32;
        for (uint64_t row=first;row<end;++row) {
            const uint32_t status=row_status[row];
            const bool rejected=status>=first_failure && status-first_failure<32 &&
                ((admitted>>(status-first_failure))&1u);
            if (valid(validity,validity_bit_offset+row) && !rejected) bits|=1u<<(row-first);
        }
        words[word]=bits;
    }
}
struct CountsSum {
    __host__ __device__ cugeo_geometry_cuda_cpp_wkb_counts operator()(const cugeo_geometry_cuda_cpp_wkb_counts& a,
                                                        const cugeo_geometry_cuda_cpp_wkb_counts& b) const {
        return {a.parts+b.parts,a.rings+b.rings,a.vertices+b.vertices};
    }
};
// Per-row failure record for the CUB status reduction.
struct FailureInput {
    const uint8_t* payload;const void* offsets;uint32_t width;const uint8_t* status;
    const uint64_t* keys=nullptr;
    __host__ __device__ cugeo_geometry_cuda_cpp_wkb_failures operator()(uint64_t row) const {
        const uint8_t value=status[row];
        row=keys ? keys[row] >> 1 : row;
        if (value<first_failure) return {0,UINT64_MAX,0,0};
        uint32_t family=0;
        if (value==CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION) family=7;
        else if (value==CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED) {
            // The structural scan admitted this record's offsets and header.
            const uint64_t start=width==8 ? uint64_t(static_cast<const int64_t*>(offsets)[row])
                                          : uint64_t(static_cast<const int32_t*>(offsets)[row]);
            family=type_family(u32(payload+start+1,payload[start]));
        }
        return {1,row,value,family};
    }
};
struct FailureMerge {
    __host__ __device__ cugeo_geometry_cuda_cpp_wkb_failures operator()(const cugeo_geometry_cuda_cpp_wkb_failures& a,
                                                          const cugeo_geometry_cuda_cpp_wkb_failures& b) const {
        cugeo_geometry_cuda_cpp_wkb_failures out=a.first_row<=b.first_row ? a : b;
        out.failed_rows=a.failed_rows+b.failed_rows;return out;
    }
};
__global__ void admit_roots(cugeo_geometry_cuda_cpp_wkb_view view, const uint64_t *selected, uint64_t first, uint64_t count,
                            cugeo_geometry_cuda_cpp_wkb_failures *out, uint32_t *non_xy) {
    uint64_t failed = 0, earliest = UINT64_MAX;
    uint32_t other_axes=0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = selected ? selected[i] : first + i;
        if (non_xy && view.states[row] != CUGEO_GEOMETRY_CUDA_NULL && view.dimensions[row] != CUGEO_GEOMETRY_CUDA_XY)
            other_axes=1;
        if (out && view.states[row] != CUGEO_GEOMETRY_CUDA_NULL && view.families[row] == 7) {
            ++failed;
            earliest = min(earliest, row);
        }
    }
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    if (non_xy) {
        other_axes=cg::reduce(warp,other_axes,cg::bit_or<uint32_t>());
        if (!warp.thread_rank() && other_axes) atomicOr(non_xy,other_axes);
    }
    failed = cg::reduce(warp, failed, cg::plus<uint64_t>());
    earliest = cg::reduce(warp, earliest, cg::less<uint64_t>());
    if (!warp.thread_rank() && failed) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&out->failed_rows), failed);
        atomicMin(reinterpret_cast<unsigned long long *>(&out->first_row), earliest);
    }
}
__global__ void init_admission(cugeo_geometry_cuda_cpp_wkb_failures *out) {
    *out = {0, UINT64_MAX, CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION, 7};
}
cudaError_t reduce_failures(void* scratch,size_t& bytes,const uint8_t* payload,const void* offsets,uint32_t width,
                            const uint8_t* status,uint64_t rows,cugeo_geometry_cuda_cpp_wkb_failures* out,cudaStream_t stream,const uint64_t* keys=nullptr) {
    const auto input=thrust::make_transform_iterator(thrust::make_counting_iterator<uint64_t>(0),
                                                     FailureInput{payload,offsets,width,status,keys});
    return cub::DeviceReduce::Reduce(scratch,bytes,input,out,int64_t(rows),FailureMerge{},
                                     cugeo_geometry_cuda_cpp_wkb_failures{0,UINT64_MAX,0,0},stream);
}

// The WKB storage image of each row the structural scan decoded: the record
// without its root SRID word (identity carries the SRID), with the decoder's
// ring closure and finite-XY checks over every leaf, nested members included.
template<class Offset>
__global__ void carrier_rows(const uint8_t* payload,const Offset* offsets,uint64_t rows,uint8_t* row_status,
                             uint64_t* sizes,uint8_t* states,uint8_t* dimensions,uint8_t* families) {
    for (uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<rows;row+=uint64_t(blockDim.x)*gridDim.x) {
        uint64_t size=0;uint8_t state=CUGEO_GEOMETRY_CUDA_NULL,dimension=CUGEO_GEOMETRY_CUDA_XY,family=0;
        if (decoded(row_status[row])) {
            const uint64_t start=uint64_t(offsets[row]),end=uint64_t(offsets[row+1]);
            const uint8_t order=payload[start];
            const WkbType header=wkb_type(u32(payload+start+1,order));
            Walk<DecodePolicy> walk{{},payload,start+5+header.srid_bytes,end,header.dimension,
                                    uint64_t(ordinates(header.dimension))*8};
            bool mixed=false;
            if (walk.body(header.family,order))
                while ((walk.leaves || walk.pending) && walk.member(order,mixed)) {}
            const uint32_t failure=walk.state ? walk.state : walk.unclosed ? CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED :
                walk.nonfinite ? CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE : 0u;
            if (failure) row_status[row]=uint8_t(failure);
            else {
                size=end-start-header.srid_bytes;state=walk.nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
                dimension=uint8_t(header.dimension);family=uint8_t(header.family);
            }
        }
        sizes[row]=size;states[row]=state;dimensions[row]=dimension;families[row]=family;
    }
    if (blockIdx.x==0 && threadIdx.x==0) sizes[rows]=0;
}
// Root headers of the WKB storage image: the byte order and the type word
// without the EWKB SRID flag, in the record's byte order.
template<class Offset>
__global__ void carrier_headers(const uint8_t* payload,const Offset* offsets,uint64_t rows,
                                const uint64_t* positions,uint8_t* output) {
    for (uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<rows;row+=uint64_t(blockDim.x)*gridDim.x) {
        if (positions[row+1]==positions[row]) continue;
        const uint64_t start=uint64_t(offsets[row]);const uint8_t order=payload[start];
        const uint32_t type=u32(payload+start+1,order)&~0x20000000u;
        uint8_t* out=output+positions[row];out[0]=order;
        for (unsigned i=0;i<4;++i) out[1+i]=uint8_t(order ? type>>(8*i) : type>>(8*(3-i)));
    }
}
// The bodies after each root header, copied by one batched memcpy.
template<class Offset>
struct CarrierBody {
    const uint8_t* payload;const Offset* offsets;const uint64_t* positions;uint8_t* output;
    __device__ uint64_t bytes(uint64_t row) const {
        const uint64_t n=positions[row+1]-positions[row];return n ? n-5 : 0;
    }
};
template<class Offset>
struct CarrierSource {
    CarrierBody<Offset> body;
    __device__ const uint8_t* operator()(uint64_t row) const {
        const uint64_t start=uint64_t(body.offsets[row]);
        if (!body.bytes(row)) return body.payload+start;
        const uint8_t order=body.payload[start];
        return body.payload+start+5+wkb_type(u32(body.payload+start+1,order)).srid_bytes;
    }
};
template<class Offset>
struct CarrierOutput {
    CarrierBody<Offset> body;
    __device__ uint8_t* operator()(uint64_t row) const { return body.output+body.positions[row]+5; }
};
template<class Offset>
struct CarrierBytes {
    CarrierBody<Offset> body;
    __device__ uint64_t operator()(uint64_t row) const { return body.bytes(row); }
};
template<class Offset>
cudaError_t carrier_bodies(void* scratch,size_t& bytes,CarrierBody<Offset> body,uint64_t rows,cudaStream_t stream) {
    const auto rows_begin=thrust::make_counting_iterator<uint64_t>(0);
    return cub::DeviceMemcpy::Batched(scratch,bytes,
        thrust::make_transform_iterator(rows_begin,CarrierSource<Offset>{body}),
        thrust::make_transform_iterator(rows_begin,CarrierOutput<Offset>{body}),
        thrust::make_transform_iterator(rows_begin,CarrierBytes<Offset>{body}),int64_t(rows),stream);
}

inline unsigned blocks(uint64_t n) { return static_cast<unsigned>((n+255)/256>65535 ? 65535 : (n+255)/256); }
// cub::DeviceScan at the CCCL 3.3 floor keeps its tile count in `int` with no
// overflow check (see primitives/bridge.cu). The shared 512-items/tile floor in
// cccl_policy.cuh is for 4/8-byte keys; this scan's 24-byte struct gets fewer
// items per thread, so it uses its own floor: every CUB scan tile has at least
// one warp of threads with at least one item each, i.e. >= 32 items. The
// provider checks this bound up front (CUGEO_GEOMETRY_CUDA_CAPACITY) before sizing scratch.
static_assert(CUGEO_GEOMETRY_CUDA_CPP_WKB_SCAN_COUNT_LIMIT==uint64_t{INT_MAX}*32,"struct-scan tile floor");
template<class Kernel>
int operand_grid(Kernel kernel,uint64_t rows,unsigned& grid) {
    const Kernel variants[]={kernel};
    cugeo_geometry_cuda::fragments::KernelResidency<Kernel,1> residency(variants,256);
    typename cugeo_geometry_cuda::fragments::KernelResidency<Kernel,1>::Launch launch{};
    if (const auto error=residency.launch(launch)) return error;
    grid=residency.grid(launch,rows);
    return 0;
}
template<class Offset> const Offset* typed(const void* offsets) { return static_cast<const Offset*>(offsets); }
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_status_init(cugeo_geometry_cuda_cpp_wkb_status* status,void* stream,uint64_t* launches) {
    init_status<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(status);
    if (launches) ++*launches; return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_scan_rows(const uint8_t* payload,uint64_t payload_bytes,const void* offsets,
    uint32_t offset_width,const uint8_t* validity,uint64_t validity_bit_offset,uint64_t rows,uint32_t kind,
    int32_t column_srid,uint32_t flags,cugeo_geometry_cuda_cpp_wkb_counts* counts,cugeo_geometry_cuda_cpp_wkb_status* status,uint8_t* row_status,
    int32_t* row_srid,void* stream,uint64_t* launches) {
    const bool counted=kind==CUGEO_GEOMETRY_CUDA_REGION || kind==CUGEO_GEOMETRY_CUDA_ANY;
    if ((offset_width!=4 && offset_width!=8) || (kind!=CUGEO_GEOMETRY_CUDA_POINT && !counted) || (counted && !counts) ||
        (rows && !row_status))
        return cudaErrorInvalidValue;
    /* The region endpoint slot is a scan input too. Launch the initializer for
     * an empty column rather than leaving counts[0] indeterminate. */
    if (!counted && !rows) return 0;
    const auto s=static_cast<cudaStream_t>(stream);const unsigned grid=rows ? blocks(rows) : 1;
    if (kind==CUGEO_GEOMETRY_CUDA_REGION) {
        if (offset_width==8) scan_rows<int64_t,CUGEO_GEOMETRY_CUDA_REGION><<<grid,256,0,s>>>(payload,payload_bytes,
            typed<int64_t>(offsets),validity,validity_bit_offset,rows,column_srid,flags,counts,status,row_status,row_srid);
        else scan_rows<int32_t,CUGEO_GEOMETRY_CUDA_REGION><<<grid,256,0,s>>>(payload,payload_bytes,typed<int32_t>(offsets),
            validity,validity_bit_offset,rows,column_srid,flags,counts,status,row_status,row_srid);
    } else if (kind==CUGEO_GEOMETRY_CUDA_ANY) {
        if (offset_width==8) scan_rows<int64_t,CUGEO_GEOMETRY_CUDA_ANY><<<grid,256,0,s>>>(payload,payload_bytes,
            typed<int64_t>(offsets),validity,validity_bit_offset,rows,column_srid,flags,counts,status,row_status,row_srid);
        else scan_rows<int32_t,CUGEO_GEOMETRY_CUDA_ANY><<<grid,256,0,s>>>(payload,payload_bytes,typed<int32_t>(offsets),
            validity,validity_bit_offset,rows,column_srid,flags,counts,status,row_status,row_srid);
    } else if (offset_width==8) scan_rows<int64_t,CUGEO_GEOMETRY_CUDA_POINT><<<grid,256,0,s>>>(payload,payload_bytes,
        typed<int64_t>(offsets),validity,validity_bit_offset,rows,column_srid,flags,nullptr,status,row_status,row_srid);
    else scan_rows<int32_t,CUGEO_GEOMETRY_CUDA_POINT><<<grid,256,0,s>>>(payload,payload_bytes,typed<int32_t>(offsets),
        validity,validity_bit_offset,rows,column_srid,flags,nullptr,status,row_status,row_srid);
    if (launches) ++*launches; return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_scan_scratch(uint64_t count,uint64_t* bytes,void* stream) {
    if (!bytes || count>CUGEO_GEOMETRY_CUDA_CPP_WKB_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue; size_t value=0;
    // int64_t(count) fixes NumItemsT (and therefore CUB's internal OffsetT) for
    // this sizing call; cugeo_geometry_cuda_cpp_wkb_exclusive_scan must use the identical
    // cast so the real launch's temp-storage request matches exactly.
    const auto status=cub::DeviceScan::ExclusiveScan(nullptr,value,static_cast<cugeo_geometry_cuda_cpp_wkb_counts*>(nullptr),
        static_cast<cugeo_geometry_cuda_cpp_wkb_counts*>(nullptr),CountsSum{},cugeo_geometry_cuda_cpp_wkb_counts{0,0,0},int64_t(count),
        static_cast<cudaStream_t>(stream));
    *bytes=value;return status;
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_exclusive_scan(cugeo_geometry_cuda_cpp_wkb_counts* values,uint64_t count,void* scratch,
    uint64_t scratch_bytes,void* stream,uint64_t* primitive_calls) {
    if (count>CUGEO_GEOMETRY_CUDA_CPP_WKB_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;size_t bytes=scratch_bytes;
    const auto status=cub::DeviceScan::ExclusiveScan(scratch,bytes,values,values,CountsSum{},
        cugeo_geometry_cuda_cpp_wkb_counts{0,0,0},int64_t(count),static_cast<cudaStream_t>(stream));
    if (status==cudaSuccess && primitive_calls) ++*primitive_calls;return status;
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_decode_points(const uint8_t* payload,uint64_t payload_bytes,const void* offsets,
    uint32_t offset_width,uint64_t rows,double* coordinates,uint8_t* states,uint8_t* dimensions,
    uint8_t* row_status,uint32_t project_xy,void* stream,uint64_t* launches) {
    if (offset_width!=4 && offset_width!=8) return cudaErrorInvalidValue;
    if (!rows) return 0;const auto s=static_cast<cudaStream_t>(stream);
    if (offset_width==8) decode_points<<<blocks(rows),256,0,s>>>(payload,payload_bytes,typed<int64_t>(offsets),
        rows,coordinates,states,dimensions,row_status,project_xy!=0);
    else decode_points<<<blocks(rows),256,0,s>>>(payload,payload_bytes,typed<int32_t>(offsets),
        rows,coordinates,states,dimensions,row_status,project_xy!=0);
    if(launches)++*launches;return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_decode_regions(const uint8_t* payload,uint64_t payload_bytes,const void* offsets,
    uint32_t offset_width,uint64_t rows,
    const cugeo_geometry_cuda_cpp_wkb_counts* counts,double* coordinates,uint8_t* states,uint8_t* dimensions,uint8_t* families,
    uint64_t* row_parts,uint64_t* part_rings,uint64_t parts,uint64_t* ring_coordinates,uint64_t rings,
    uint64_t vertices,uint64_t* ring_sources,uint8_t* row_status,uint32_t project_xy,
    uint8_t null_family,void* stream,uint64_t* launches) {
    if (offset_width!=4 && offset_width!=8) return cudaErrorInvalidValue;
    if (payload_bytes>ring_offset_mask) return cudaErrorInvalidValue;
    if (null_family<1 || null_family>6) return cudaErrorInvalidValue;
    const auto s=static_cast<cudaStream_t>(stream);
    // Always launched (grid of one for an empty column): it writes endpoints.
    if (offset_width==8) emit_rings<<<rows ? blocks(rows) : 1,256,0,s>>>(payload,payload_bytes,
        typed<int64_t>(offsets),rows,counts,states,dimensions,families,row_parts,
        part_rings,parts,ring_coordinates,rings,vertices,ring_sources,row_status,project_xy!=0,
        null_family);
    else emit_rings<<<rows ? blocks(rows) : 1,256,0,s>>>(payload,payload_bytes,typed<int32_t>(offsets),
        rows,counts,states,dimensions,families,row_parts,part_rings,parts,
        ring_coordinates,rings,vertices,ring_sources,row_status,project_xy!=0,null_family);
    if(launches)++*launches;
    if (const auto launch=cudaGetLastError()) return launch;
    if (vertices) {
        copy_vertices<<<blocks(vertices),256,0,s>>>(payload,payload_bytes,counts,rows,ring_coordinates,
            ring_sources,rings,vertices,coordinates,row_status,project_xy!=0);
        if(launches)++*launches;
    }
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_carrier_rows(const uint8_t* payload,const void* offsets,uint32_t offset_width,
    uint64_t rows,uint8_t* row_status,uint64_t* sizes,uint8_t* states,uint8_t* dimensions,uint8_t* families,
    void* stream,uint64_t* launches) {
    if ((offset_width!=4 && offset_width!=8) || !sizes) return cudaErrorInvalidValue;
    const auto s=static_cast<cudaStream_t>(stream);const unsigned grid=rows ? blocks(rows) : 1;
    if (offset_width==8) carrier_rows<<<grid,256,0,s>>>(payload,typed<int64_t>(offsets),rows,row_status,sizes,
                                                        states,dimensions,families);
    else carrier_rows<<<grid,256,0,s>>>(payload,typed<int32_t>(offsets),rows,row_status,sizes,states,
                                        dimensions,families);
    if (launches) ++*launches;return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_carrier_copy(const uint8_t* payload,const void* offsets,uint32_t offset_width,
    uint64_t rows,const uint64_t* positions,uint8_t* output,void* scratch,uint64_t* scratch_bytes,void* stream,
    uint64_t* launches,uint64_t* primitive_calls) {
    if ((offset_width!=4 && offset_width!=8) || !scratch_bytes) return cudaErrorInvalidValue;
    const auto s=static_cast<cudaStream_t>(stream);size_t bytes=*scratch_bytes;
    const auto bodies=[&](auto* typed_offsets) {
        using Offset=std::remove_const_t<std::remove_pointer_t<decltype(typed_offsets)>>;
        return carrier_bodies(scratch,bytes,CarrierBody<Offset>{payload,typed_offsets,positions,output},rows,s);
    };
    if (!scratch) {
        const auto status=offset_width==8 ? bodies(typed<int64_t>(offsets)) : bodies(typed<int32_t>(offsets));
        *scratch_bytes=bytes;return status;
    }
    if (!rows) return 0;
    if (offset_width==8) carrier_headers<<<blocks(rows),256,0,s>>>(payload,typed<int64_t>(offsets),rows,positions,output);
    else carrier_headers<<<blocks(rows),256,0,s>>>(payload,typed<int32_t>(offsets),rows,positions,output);
    if (launches) ++*launches;
    if (const auto launch=cudaGetLastError()) return launch;
    const auto status=offset_width==8 ? bodies(typed<int64_t>(offsets)) : bodies(typed<int32_t>(offsets));
    if (status==cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_admitted_validity(const uint8_t* validity,uint64_t validity_bit_offset,
    const uint8_t* row_status,uint64_t rows,uint32_t admitted,uint32_t* words,void* stream,uint64_t* launches) {
    if (!rows) return 0;
    if (!row_status || !words) return cudaErrorInvalidValue;
    admitted_validity<<<blocks((rows+31)/32),256,0,static_cast<cudaStream_t>(stream)>>>(
        validity,validity_bit_offset,row_status,rows,admitted,words);
    if (launches) ++*launches;return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_failure_scratch(uint64_t rows,uint64_t* bytes,void* stream) {
    if (!bytes) return cudaErrorInvalidValue;size_t value=0;
    const auto status=reduce_failures(nullptr,value,nullptr,nullptr,4,nullptr,rows,nullptr,
                                      static_cast<cudaStream_t>(stream));
    *bytes=value;return status;
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_summarize_failures(const uint8_t* payload,const void* offsets,uint32_t offset_width,
    const uint8_t* row_status,uint64_t rows,cugeo_geometry_cuda_cpp_wkb_failures* out,void* scratch,uint64_t scratch_bytes,
    void* stream,uint64_t* primitive_calls) {
    if (offset_width!=4 && offset_width!=8) return cudaErrorInvalidValue;size_t bytes=scratch_bytes;
    const auto status=reduce_failures(scratch,bytes,payload,offsets,offset_width,row_status,rows,out,
                                      static_cast<cudaStream_t>(stream));
    if (status==cudaSuccess && primitive_calls) ++*primitive_calls;return status;
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_admission(cugeo_geometry_cuda_cpp_wkb_view view, const uint64_t *selected,
                                               uint64_t first, uint64_t count, cugeo_geometry_cuda_cpp_wkb_failures *out,
                                               void *stream, uint64_t *launches, uint32_t *non_xy) {
    if (!out && !non_xy) return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    unsigned grid = 0;
    if (const auto error = operand_grid(admit_roots, count, grid))
        return error;
    if (out) {
        init_admission<<<1, 1, 0, s>>>(out);
        if (const auto error = cudaGetLastError()) return error;
    }
    if (non_xy)
        if (const auto error=cudaMemsetAsync(non_xy,0,sizeof(*non_xy),s)) return error;
    admit_roots<<<grid, 256, 0, s>>>(view, selected, first, count, out, non_xy);
    if (launches)
        *launches += out ? 2 : 1;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_counts(cugeo_geometry_cuda_cpp_wkb_view view,cugeo_geometry_cuda_cpp_wkb_operand_domain domain,
    const uint8_t* selected,
    int32_t srid,uint32_t region,cugeo_geometry_cuda_cpp_wkb_counts* counts,cugeo_geometry_cuda_cpp_wkb_counts* total,
    cugeo_geometry_cuda_cpp_wkb_operand_metadata* metadata,
    uint8_t* row_status,void* stream,uint64_t* launches) {
    unsigned grid=0;const auto s=static_cast<cudaStream_t>(stream);
    const auto rows=domain.keys ? domain.rows : view.rows;
    if (const auto error=cudaMemsetAsync(&metadata->selected_rows,0,sizeof(metadata->selected_rows),s)) return error;
    if (region) {
        if ((!counts)==(!total)) return cudaErrorInvalidValue;
        if (total)
            if (const auto error=cudaMemsetAsync(total,0,sizeof(*total),s)) return error;
        if (const auto error=operand_grid(scan_rows<int64_t,CUGEO_GEOMETRY_CUDA_ANY,true>,rows,grid)) return error;
        scan_rows<int64_t,CUGEO_GEOMETRY_CUDA_ANY,true><<<grid,256,0,s>>>(view.payload,view.payload_bytes,view.offsets,nullptr,0,
            rows,srid,view.explicit_srid ? CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID : 0,counts,&metadata->facts,row_status,nullptr,view,selected,&metadata->empty_parts,domain,&metadata->selected_rows,total);
    } else {
        if (const auto error=operand_grid(scan_rows<int64_t,CUGEO_GEOMETRY_CUDA_POINT,true>,rows,grid)) return error;
        scan_rows<int64_t,CUGEO_GEOMETRY_CUDA_POINT,true><<<grid,256,0,s>>>(view.payload,view.payload_bytes,view.offsets,nullptr,0,
            rows,srid,view.explicit_srid ? CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID : 0,nullptr,&metadata->facts,row_status,nullptr,view,selected,&metadata->empty_parts,domain,&metadata->selected_rows);
    }
    if (launches) ++*launches;
    return cudaGetLastError();
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_copy(cugeo_geometry_cuda_cpp_wkb_view view,cugeo_geometry_cuda_cpp_wkb_operand_domain domain,uint32_t region,
    const cugeo_geometry_cuda_cpp_wkb_counts* counts,double* coordinates,uint8_t* states,uint8_t* dimensions,
    uint8_t* families,uint64_t* row_parts,uint64_t* part_rings,uint64_t parts,
    uint64_t* ring_coordinates,uint64_t rings,uint64_t vertices,uint64_t* ring_sources,
    uint8_t* row_status,uint8_t null_family,const uint8_t* original_families,
    uint8_t* source_families,void* stream,uint64_t* launches,const uint8_t* selected) {
    if (bool(original_families)!=bool(source_families) || (!region && source_families))
        return cudaErrorInvalidValue;
    const auto s=static_cast<cudaStream_t>(stream);
    const auto rows=domain.keys ? domain.rows : view.rows;
    if (!region) {
        if (!rows) return 0;
        unsigned grid=0;
        if (const auto error=operand_grid(decode_points<int64_t,true>,rows,grid)) return error;
        decode_points<int64_t,true><<<grid,256,0,s>>>(view.payload,view.payload_bytes,
            view.offsets,rows,coordinates,states,dimensions,row_status,false,view,domain,selected);
    } else {
        unsigned grid=0;
        if (const auto error=operand_grid(emit_rings<int64_t,true>,rows,grid)) return error;
        emit_rings<int64_t,true><<<grid,256,0,s>>>(view.payload,
            view.payload_bytes,view.offsets,rows,counts,states,dimensions,families,row_parts,
            part_rings,parts,ring_coordinates,rings,vertices,ring_sources,row_status,false,null_family,view,domain,
            original_families,source_families);
    }
    if (launches) ++*launches;
    if (const auto error=cudaGetLastError()) return error;
    if (region && vertices) {
        unsigned grid=0;
        if (const auto error=operand_grid(copy_vertices<true>,vertices,grid)) return error;
        copy_vertices<true><<<grid,256,0,s>>>(view.payload,view.payload_bytes,counts,
            rows,ring_coordinates,ring_sources,rings,vertices,coordinates,row_status,false);
        if (launches) ++*launches;
    }
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_operand_failures(
    const uint8_t* payload,const int64_t* offsets,const uint8_t* row_status,
    cugeo_geometry_cuda_cpp_wkb_operand_domain domain,cugeo_geometry_cuda_cpp_wkb_failures* out,
    void* scratch,uint64_t scratch_bytes,void* stream,uint64_t* primitive_calls) {
    size_t bytes=scratch_bytes;
    const auto status=reduce_failures(scratch,bytes,payload,offsets,8,row_status,
        domain.rows,out,static_cast<cudaStream_t>(stream),domain.keys);
    if (status==cudaSuccess && primitive_calls) ++*primitive_calls;
    return status;
}
