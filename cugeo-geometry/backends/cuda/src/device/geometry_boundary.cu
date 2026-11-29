// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_boundary.h"
#include "segments/primitives.cuh"
#include "../fragments/kernel_residency.cuh"
#include "../io/geometry_export.h"
#include "../io/wkb_walk.cuh"
#include "cugeo/geometry/cuda/api.h"

namespace cugeo_geometry_cuda::boundary {
namespace {
using namespace cugeo_geometry_cuda_export_wkb;
__device__ uint8_t state(Source s, uint64_t row) {
    return s.selected && !s.selected[row] ? uint8_t(CUGEO_GEOMETRY_CUDA_NULL)
        : s.column.states[s.column.operand_rows.slot(row)];
}
struct Row { uint64_t begin=0, end=0, vertex=0, vertices=0; uint8_t family=0; };
__device__ Row row_of(Source s, uint64_t row) {
    const auto& g=s.column;
    const auto slot=g.operand_rows.slot(row);
    if (s.point || g.families[slot]==1) return {0,0,0,0,1};
    const auto a=g.part_rings[g.row_parts[slot]], b=g.part_rings[g.row_parts[slot+1]];
    const auto v=g.ring_coordinates[a], n=g.ring_coordinates[b]-v;
    if (g.families[slot]==2 && n<=1) return {0,0,0,0,4};
    return {a,b,v,n,uint8_t(a==b ? (g.families[slot]==3 ? 5 : 7) : b-a==1 ? 2 : 5)};
}
__global__ void count_rows(Source s, Counts* counts, Control* control) {
    cugeo_geometry_cuda_cpp_wkb_summary summary{};
    for (uint64_t i=segments::thread_index();i<=s.rows;i+=segments::thread_count()) {
        counts[i]={};
        if (i==s.rows) continue;
        summary.axes_mask=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        if (!state(s,i)) continue;
        const auto& g=s.column;
        const auto slot=g.operand_rows.slot(i);
        const auto family=s.point ? 1u : g.source_families && g.source_families[slot]
            ? g.source_families[slot] : g.families[slot];
        const auto r=row_of(s,i);
        if (g.dimensions[slot]!=CUGEO_GEOMETRY_CUDA_XY || (family!=1 && family!=3 && family!=6 && r.family!=4) ||
            (!s.point && g.imaged(slot))) {
            atomicMin(reinterpret_cast<unsigned long long*>(&control->unsupported),i);
            continue;
        }
        const uint64_t rings=r.end-r.begin;
        bool capacity=rings>UINT32_MAX;
        if (r.vertices>UINT32_MAX)
            for (uint64_t k=r.begin;k<r.end;++k)
                capacity|=g.ring_coordinates[k+1]-g.ring_coordinates[k]>UINT32_MAX;
        if (capacity) atomicMin(reinterpret_cast<unsigned long long*>(&control->capacity),i);
        counts[i]={r.family==1 ? 21 : 9+(rings>1 ? 9*rings : 0)+16*r.vertices,rings,r.vertices};
        cugeo_geometry_cuda_cpp_wkb_summary row{};
        row.parts=r.family<=2 ? 1 : rings;
        // Admitted polygonal rings have at least four vertices; every emitted
        // LineString is nonempty, even when a MultiPolygon has ringless parts.
        row.empty_parts=r.family==1;
        row.fields=r.family==1 ? 2 : 2+(rings>1 ? 3*rings : rings);
        row.max_fields=row.fields;row.max_row_bytes=counts[i].bytes;
        row.root_facts=1u<<(r.family-1);
        row.present_axes=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        add_wkb_summary(summary,row);
    }
    publish_wkb_summary(summary,&control->summary);
}
struct Sum {
    __host__ __device__ Counts operator()(Counts a, Counts b) const {
        const auto sum=[] (uint64_t x,uint64_t y) {
            return y>UINT64_MAX-x ? UINT64_MAX : x+y;
        };
        return {sum(a.bytes,b.bytes),sum(a.rings,b.rings),sum(a.vertices,b.vertices)};
    }
};
template<bool Rings>
__device__ uint64_t owner(const Counts* bases,uint64_t rows,uint64_t item) {
    return segments::first_at_least(0,rows,item+1,[=] (uint64_t row) {
        return Rings ? bases[row+1].rings : bases[row+1].vertices;
    });
}
__global__ void write_rows(Source s,const Counts* bases,cugeo_geometry_cuda_cpp_wkb_view out) {
    for (uint64_t i=segments::thread_index();i<=s.rows;i+=segments::thread_count()) {
        const_cast<int64_t*>(out.offsets)[i]=int64_t(bases[i].bytes);
        if (i==s.rows) continue;
        const auto st=state(s,i);
        const auto r=st ? row_of(s,i) : Row{};
        const_cast<uint8_t*>(out.states)[i]=!st ? CUGEO_GEOMETRY_CUDA_NULL : r.vertices ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
        const_cast<uint8_t*>(out.families)[i]=r.family;
        const_cast<uint8_t*>(out.dimensions)[i]=CUGEO_GEOMETRY_CUDA_XY;
        if (!st) continue;
        auto* payload=const_cast<uint8_t*>(out.payload);
        auto pos=bases[i].bytes;
        put_header(payload,pos,r.family,CUGEO_GEOMETRY_CUDA_XY,{},true);
        if (r.family==1) {
            const auto nan=__longlong_as_double(0x7ff8000000000000ll);
            put_f64(payload,pos,nan);put_f64(payload,pos,nan);
        } else put_u32(payload,pos,uint32_t(r.family==2 ? r.vertices : r.end-r.begin));
    }
}
__global__ void write_rings(Source s,const Counts* bases,uint64_t rings,uint64_t* ring_bytes,
                            uint8_t* payload) {
    for (uint64_t k=segments::thread_index();k<rings;k+=segments::thread_count()) {
        const auto row=owner<true>(bases,s.rows,k);
        const auto r=row_of(s,row);
        const auto offset=k-bases[row].rings, ring=r.begin+offset;
        auto pos=bases[row].bytes+9+16*(s.column.ring_coordinates[ring]-r.vertex);
        if (r.end-r.begin>1) {
            pos+=9*offset;
            put_header(payload,pos,2,CUGEO_GEOMETRY_CUDA_XY,{},false);
            put_u32(payload,pos,uint32_t(s.column.ring_coordinates[ring+1]-s.column.ring_coordinates[ring]));
        }
        ring_bytes[k]=pos;
    }
}
__global__ void write_vertices(Source s,const Counts* bases,uint64_t vertices,const uint64_t* ring_bytes,
                               uint8_t* payload) {
    for (uint64_t k=segments::thread_index();k<vertices;k+=segments::thread_count()) {
        const auto row=owner<false>(bases,s.rows,k);
        const auto r=row_of(s,row);
        const auto v=r.vertex+k-bases[row].vertices;
        const auto ring=r.begin+segments::last_at_most(s.column.ring_coordinates+r.begin,r.end-r.begin,v);
        auto pos=ring_bytes[bases[row].rings+ring-r.begin]+16*(v-s.column.ring_coordinates[ring]);
        put_f64(payload,pos,s.column.coordinates[4*v]);
        put_f64(payload,pos,s.column.coordinates[4*v+1]);
    }
}
// Apply Boundary's NULL/selection rule and validate dimensions. Publish also
// writes the normalized Point state, dimension and coordinate slots.
template<bool Publish>
__global__ void point_rows(Source s,double* coordinates,uint8_t* states,uint8_t* dimensions,uint64_t* unsupported) {
    bool present=false;
    for (uint64_t i=segments::thread_index();i<s.rows;i+=segments::thread_count()) {
        const auto st=state(s,i);
        present|=st!=0;
        if (st && s.column.dimensions[s.column.operand_rows.slot(i)]!=CUGEO_GEOMETRY_CUDA_XY)
            atomicMin(reinterpret_cast<unsigned long long*>(unsupported),i);
        if constexpr (Publish) {
            states[i]=st ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NULL;
            dimensions[i]=CUGEO_GEOMETRY_CUDA_XY;
            for (unsigned a=0;a<4;++a) coordinates[4*i+a]=0;
        }
    }
    if (present) atomicAnd(reinterpret_cast<unsigned long long*>(unsupported),~kAbsent);
}
template<auto Kernel,bool Resident=true,class... Args>
int run(uint64_t n,segments::Workspace& ws,Args... args) {
    if constexpr (Resident) {
        constexpr decltype(Kernel) variants[]={Kernel};
        static fragments::KernelResidency<decltype(Kernel),1> residency(variants,segments::kThreads);
        typename decltype(residency)::Launch launch;
        if (const auto status=residency.launch(launch)) return status;
        launch.kernel<<<residency.grid(launch,n),residency.threads(),0,ws.stream>>>(args...);
    } else {
        int device=0,limit=0;
        if (const auto status=cudaGetDevice(&device)) return status;
        if (const auto status=cudaDeviceGetAttribute(&limit,cudaDevAttrMaxGridDimX,device)) return status;
        const auto needed=n/segments::kThreads+(n%segments::kThreads!=0);
        const auto blocks=needed ? (needed<uint64_t(limit) ? needed : uint64_t(limit)) : 1;
        Kernel<<<unsigned(blocks),segments::kThreads,0,ws.stream>>>(args...);
    }
    ++ws.launches;
    return cudaGetLastError();
}
}
int count(Source s,Counts* counts,Control* control,segments::Workspace& ws) {
    if (auto status=cudaMemsetAsync(control,255,offsetof(Control,summary),ws.stream)) return status;
    if (auto status=cudaMemsetAsync(&control->summary,0,sizeof(control->summary),ws.stream)) return status;
    return run<count_rows>(s.rows+1,ws,s,counts,control);
}
int scan(Counts* counts,uint64_t rows,segments::Workspace& ws) {
    return segments::exclusive_scan(counts,rows+1,Sum{},Counts{},ws);
}
int write(Source s,const Counts* bases,Counts totals,cugeo_geometry_cuda_cpp_wkb_view out,uint64_t* ring_bytes,
           segments::Workspace& ws) {
    if (auto status=run<write_rows>(s.rows+1,ws,s,bases,out)) return status;
    auto* payload=const_cast<uint8_t*>(out.payload);
    if (totals.rings)
        if (auto status=run<write_rings>(totals.rings,ws,s,bases,totals.rings,ring_bytes,payload)) return status;
    // Independent vertex copies let the scheduler distribute work beyond resident blocks.
    if (totals.vertices)
        return run<write_vertices,false>(totals.vertices,ws,s,bases,totals.vertices,ring_bytes,payload);
    return 0;
}
int points(Source s,double* coordinates,uint8_t* states,uint8_t* dimensions,uint64_t* unsupported,segments::Workspace& ws) {
    if (const auto status=cudaMemsetAsync(unsupported,255,sizeof(*unsupported),ws.stream)) return status;
    if (coordinates)
        return run<point_rows<true>>(s.rows,ws,s,coordinates,states,dimensions,unsupported);
    return run<point_rows<false>>(s.rows,ws,s,coordinates,states,dimensions,unsupported);
}
}
