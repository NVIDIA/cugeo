// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_union_workspace.hpp"
#include "../io/filegdb_bridge.h"
#include "../device/filegdb_polygons.h"
#include "../geometry/region_layout.h"
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
namespace fg = cugeo_geometry_cuda::filegdb;
struct StagingLayout {
    Layout layout;
    uint64_t co,st,di,fa,rp,pr,rc;
    StagingLayout(uint64_t rows,fg::Counts n) {
        co=layout.slot(mul(n.vertices,32)); st=layout.slot(rows); di=layout.slot(rows); fa=layout.slot(rows);
        rp=layout.slot(mul(add(rows,1),8)); pr=layout.slot(mul(add(n.parts,1),8)); rc=layout.slot(mul(add(n.rings,1),8));
    }
    fg::Output view(Buffer& b) const {
        return {at<double>(b,co),at<uint8_t>(b,st),at<uint8_t>(b,di),at<uint8_t>(b,fa),
                at<uint64_t>(b,rp),at<uint64_t>(b,pr),at<uint64_t>(b,rc)};
    }
};
struct Fill {
    fg::Output input;
    uint8_t null_family;
    cudaError_t error=cudaSuccess;
    static int copy(void* state,const cugeo_geometry_cuda_cuda_geometry_desc* output) {
        auto& self=*static_cast<Fill*>(state);
        self.error=static_cast<cudaError_t>(fg::publish(self.input,output->geometry,self.null_family,output->producer_stream));
        return self.error!=cudaSuccess;
    }
};
// The refinement bounds: CUGEO_GEOMETRY_CUDA_TEST_FILEGDB_RING_WORK_LIMIT (tests only), a
// decimal count below 2^64 read on each decode, replaces the per-ring bound;
// any other spelling or value is CUGEO_GEOMETRY_CUDA_UNSUPPORTED.
fg::RefineLimits refine_limits() {
    fg::RefineLimits limits{CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT,CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT};
    const char* value=std::getenv("CUGEO_GEOMETRY_CUDA_TEST_FILEGDB_RING_WORK_LIMIT");
    if (!value) return limits;
    char* end=nullptr;
    errno=0;
    limits.ring=std::strtoull(value,&end,10);
    require(*value>='0' && *value<='9' && !*end && errno!=ERANGE,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "CUGEO_GEOMETRY_CUDA_TEST_FILEGDB_RING_WORK_LIMIT is not a decimal count");
    return limits;
}
void reject(uint64_t packed) {
    const auto code=uint32_t(packed&255);
    char text[160];
    std::snprintf(text,sizeof(text),"invalid FileGDB row %llu: geometry status %u",
                  static_cast<unsigned long long>(packed>>8),unsigned(code));
    const bool unsupported=code==CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE || code==CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_ENCODING;
    require(code<=CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_CLOSURE || unsupported,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"unknown FileGDB row outcome");
    throw Failure(unsupported ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,text);
}
}
cugeo_geometry_cuda_status geometry_decode_filegdb(void* context,const cugeo_geometry_cuda_cuda_filegdb_desc* in,void** out,
                                    cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic,[&] {
        auto* c=static_cast<Context*>(context);
        Scope scope(c);
        require(in->device_ordinal==c->options.device_ordinal && in->cuda_context==c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"FileGDB context/device mismatch");
        stream_owner(c,in->producer_stream); assurance(in->identity);
        require(in->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "this descriptor supplies one uniform SRID and no per-value label span");
        require(in->geometry_type>=1 && in->geometry_type<=6,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"FileGDB declared geometry family is unsupported");
        require(in->allowed_axes<=CUGEO_GEOMETRY_CUDA_XYZM,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid FileGDB admitted axes");
        const bool admit_rejected=in->flags&CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED;
        if (admit_rejected) {
            for (unsigned axis=0;axis<4;++axis) {
                if (axis>=2 && !(in->allowed_axes&(1u<<(axis-2)))) continue;
                require(std::isfinite(in->origin[axis]) && std::isfinite(in->scale[axis]) && in->scale[axis]>0,
                        CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid FileGDB quantization for an allowed axis");
            }
        }
        const auto kind=in->geometry_type==1 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
        require(in->kind==CUGEO_GEOMETRY_CUDA_ANY || in->kind==kind,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"FileGDB family differs from requested layout");
        require(!in->source_srid || in->source_srid==in->identity.srid,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"FileGDB source SRID differs from identity");
        const uint64_t rows=in->rows;
        require(rows<fg::scan_count_limit,CUGEO_GEOMETRY_CUDA_CAPACITY,"FileGDB prefix-scan extent exceeded");
        require(in->span_bytes==mul(rows,8),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"FileGDB offset/length span mismatch");
        require(!rows || (in->offsets && in->lengths && reinterpret_cast<uintptr_t>(in->offsets)%8==0 &&
                         reinterpret_cast<uintptr_t>(in->lengths)%8==0),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing or misaligned FileGDB offset/length array");
        require(!in->data_bytes || in->data,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing FileGDB field bytes");
        if (in->validity_encoding==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID) {
            require(!in->validity && !in->validity_bytes && !in->validity_bit_offset,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"ALL_VALID FileGDB column carries a bitmap");
        } else {
            require(in->validity_encoding==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown FileGDB validity encoding");
            require(in->validity_bytes==add(add(in->validity_bit_offset,rows),7)/8 &&
                    (!in->validity_bytes || in->validity),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"FileGDB validity bitmap extent mismatch");
        }
        require(in->row_status ? (admit_rejected ? in->row_status_bytes>=rows : in->row_status_bytes==rows)
                               : (!in->row_status_bytes && (!admit_rejected || !rows)),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"FileGDB status span mismatch");
        device_span(c,in->data,in->data_bytes); device_span(c,in->offsets,in->span_bytes);
        device_span(c,in->lengths,in->span_bytes); device_span(c,in->validity,in->validity_bytes);
        device_span(c,in->row_status,in->row_status_bytes);
        disjoint_output({in->row_status,in->row_status_bytes},{{in->data,in->data_bytes},{in->offsets,in->span_bytes},
                        {in->lengths,in->span_bytes},{in->validity,in->validity_bytes}},"FileGDB status overlaps an input");
        Event ready; driver(cuEventRecord(ready.value,in->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
        stats->runtime_baseline=driver_memory().residency();
        AllocationPlan plan(c,stats);
        ContextWorkspace workspace(c,stats);
        uint64_t scan_bytes=0;
        launched(fg::scan_scratch(add(rows,1),&scan_bytes,c->stream),"FileGDB scan scratch query failed");
        Layout sl;
        const auto counts_at=sl.slot(add(mul(add(rows,1),sizeof(fg::Counts)),sizeof(fg::Evidence)));
        const auto spans_at=sl.slot(mul(rows,sizeof(fg::Span))),sources_at=sl.slot(mul(rows,sizeof(fg::Source))),
                   status_at=sl.slot(mul(rows,sizeof(fg::RowStatus))),scan_at=sl.slot(scan_bytes);
        Buffer scratch(c,sl.bytes);
        auto* counts=at<fg::Counts>(scratch,counts_at);
        auto* evidence=reinterpret_cast<fg::Evidence*>(counts+rows+1);
        auto* status=at<fg::RowStatus>(scratch,status_at);
        fg::Column column{in->data,in->data_bytes,at<fg::Span>(scratch,spans_at),rows,{}, {},in->geometry_type,in->allowed_axes};
        std::memcpy(column.origin,in->origin,sizeof(column.origin)); std::memcpy(column.scale,in->scale,sizeof(column.scale));
        struct Packet { fg::Counts total; fg::Evidence facts; } packet;
        static_assert(sizeof(Packet)==sizeof(fg::Counts)+sizeof(fg::Evidence));
        {
            Drain drain{c};
            launched(fg::prepare(*in,at<fg::Span>(scratch,spans_at),c->stream),"FileGDB span preparation failed");
            launched(fg::scan_rows(column,counts,at<fg::Source>(scratch,sources_at),status,c->stream),"FileGDB row scan failed");
            launched(fg::exclusive_scan(counts,add(rows,1),at<uint8_t>(scratch,scan_at),scan_bytes,c->stream),"FileGDB count scan failed");
            stats->kernel_launches+=2; ++stats->primitive_calls;
            launched(fg::summarize(status,{},rows,evidence,workspace,admit_rejected),"FileGDB status summary failed");
            if (in->row_status && rows) {
                driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(in->row_status),
                        reinterpret_cast<CUdeviceptr>(status),rows,static_cast<CUstream>(c->stream)));
                stats->d2d_bytes+=rows;
            }
            workspace.download(&packet,counts+rows,sizeof(packet)); drain.settled();
        }
        if (packet.facts.failure!=UINT64_MAX) reject(packet.facts.failure);
        require(!packet.total.overflow,CUGEO_GEOMETRY_CUDA_CAPACITY,"FileGDB count sum overflow");
        auto total=packet.total;
        StagingLayout staged_layout(rows,total);
        Buffer staged(c,staged_layout.layout.bytes);
        std::unique_ptr<Buffer> assembled;
        auto decoded=staged_layout.view(staged);
        fg::Evidence facts;
        {
            Drain drain{c};
            launched(fg::emit(column,counts,at<fg::Source>(scratch,sources_at),status,decoded,c->stream),"FileGDB coordinate emission failed");
            ++stats->kernel_launches;
            if (in->geometry_type==3 || in->geometry_type==6) {
                assembled=std::make_unique<Buffer>(c,staged_layout.layout.bytes);
                const auto ordered=staged_layout.view(*assembled);
                bool exhausted=false;
                launched(fg::assemble_polygons(column,counts,decoded,total,ordered,workspace,total.parts,
                             refine_limits(),exhausted),
                         "FileGDB polygon assembly failed");
                require(!exhausted,CUGEO_GEOMETRY_CUDA_CAPACITY,"FileGDB polygon ring refinement exceeds its work bound");
                decoded=ordered;
            }
            launched(fg::summarize(nullptr,decoded,rows,evidence,workspace),"FileGDB geometry facts failed");
            workspace.download(&facts,evidence,sizeof(facts)); drain.settled();
        }
        auto shape=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
        shape.cuda_context=c->context; shape.device_ordinal=c->options.device_ordinal;
        shape.producer_stream=static_cast<CUstream>(c->stream);
        shape.family_mask=facts.families ? facts.families : 1u<<(in->geometry_type-1);
        shape.axes_mask=facts.axes ? facts.axes : CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
        shape.geometry=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
        auto& g=shape.geometry;
        g.kind=kind; g.rows=rows; g.vertices=kind==CUGEO_GEOMETRY_CUDA_POINT ? rows : total.vertices;
        g.parts=kind==CUGEO_GEOMETRY_CUDA_POINT ? 0 : total.parts; g.rings=kind==CUGEO_GEOMETRY_CUDA_POINT ? 0 : total.rings;
        g.coordinate_stride_bytes=32; g.coordinates_bytes=mul(g.vertices,32);
        g.states_bytes=rows; g.dimensions_bytes=rows; g.identity=in->identity;
        if (kind==CUGEO_GEOMETRY_CUDA_REGION) {
            g.families_bytes=rows; g.row_parts_bytes=mul(add(rows,1),8);
            g.part_rings_bytes=mul(add(total.parts,1),8); g.ring_coordinates_bytes=mul(add(total.rings,1),8);
        }
        Fill fill{decoded,cugeo_geometry_cuda::geometry::null_family(shape.family_mask,uint8_t(in->geometry_type))};
        auto imported=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        const auto result=geometry_fill(c,&shape,Fill::copy,&fill,out,&imported,diagnostic);
        stats->kernel_launches+=imported.kernel_launches+workspace.launches+1;
        stats->primitive_calls+=workspace.primitive_calls;
        stats->h2d_bytes+=imported.h2d_bytes; stats->d2h_bytes+=imported.d2h_bytes;
        stats->d2d_bytes+=imported.d2d_bytes; stats->scalar_reads+=imported.scalar_reads;
        launched(fill.error,"FileGDB publication copy failed");
        require(result==CUGEO_GEOMETRY_CUDA_SUCCESS,result,diagnostic ? diagnostic->message : "FileGDB geometry fill failed");
        const auto* owned=static_cast<Geometry*>(*out);
        stats->retained_bytes=owned->buffer->bytes;
        stats->scratch_bytes=std::max(workspace.scratch_peak(),add(pin_bytes({&scratch,&staged,assembled.get()}),imported.scratch_bytes));
        stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&scratch,&staged,assembled.get()});
        stats->observed_peak=driver_memory().residency();
    });
}
}
