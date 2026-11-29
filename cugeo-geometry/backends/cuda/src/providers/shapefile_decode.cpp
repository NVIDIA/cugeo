// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ESRI Shapefile geometry decode. The .shx index and both file headers are
// parsed on the host (io/shapefile_index.cpp); the records are validated and
// gathered from the device-resident .shp by io/shapefile_decode.cu into the
// provider's normalized layout.
#include "cuda_cpp_internal.hpp"
#include "../io/shapefile_decode.h"
#include "../io/shapefile_index.hpp"
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
namespace shp = cugeo_geometry_cuda::shapefile;

cugeo_geometry_cuda_rt_identity sx(const cugeo_geometry_cuda_geometry_identity& x) { return {x.hi,x.lo,x.assurance_hi,x.assurance_lo,x.assurance,x.srid}; }

struct ReadyEvent {
    CUevent value=nullptr;
    ReadyEvent() { driver(cuEventCreate(&value,CU_EVENT_DISABLE_TIMING)); }
    ~ReadyEvent() { if (value) cuEventDestroy(value); }
};

void raise_rejection(shp::Rejection rejection,const std::string& message) {
    throw Failure(rejection==shp::Rejection::kUnsupported ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,message.c_str());
}

// The diagnostic of a decode that fails on the packed failure word.
void describe(uint64_t packed_complement,char* message,size_t bytes) {
    const auto packed=~packed_complement; const auto code=unsigned(packed&0xff);
    static const char* reasons[]={"malformed record","record lies outside the .shp record area",
        "record number or content length differs from the .shx","shape type is neither Null nor the file's type",
        "record content is truncated","negative or inconsistent part/point counts",
        "parts[] is not zero-based, strictly increasing and in range","line part has fewer than 2 or ring fewer than 4 points",
        "ring is not XY-closed","non-finite X or Y","hole assignment exceeds its work bound"};
    std::snprintf(message,bytes,"invalid Shapefile row %llu: %s",static_cast<unsigned long long>(packed>>8),
                  code<sizeof(reasons)/sizeof(*reasons) ? reasons[code] : reasons[0]);
}

void raise_row_error(uint64_t packed_complement) {
    char message[192];
    describe(packed_complement,message,sizeof(message));
    throw Failure(unsigned(~packed_complement&0xff)==CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                  message);
}
}

cugeo_geometry_cuda_status geometry_decode_shapefile(void* context,const cugeo_geometry_cuda_cuda_shapefile_desc* input,void** out,cugeo_geometry_cuda_stats* stats,
                                       cugeo_geometry_cuda_diagnostic* d) noexcept {
    auto* c=static_cast<Context*>(context);
    return guarded(d,[&] {
        Scope scope(c);
        require(input->device_ordinal==c->options.device_ordinal && input->cuda_context==c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"Shapefile context/device mismatch");
        stream_owner(c,input->producer_stream); assurance(input->identity);
        require(input->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "this descriptor supplies one uniform SRID and no per-value label span");
        require(input->shx && input->shp,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing .shp or .shx bytes");

        // Host: the .shx index and its header.
        shp::Header header; std::vector<shp::Entry> entries; std::string message;
        if (const auto rejection=shp::parse_index(input->shx,input->shx_bytes,header,entries,message);rejection!=shp::Rejection::kNone)
            raise_rejection(rejection,message);
        const int base=shp::base_type(header.shape_type);
        uint32_t kind=input->kind;
        if (kind==CUGEO_GEOMETRY_CUDA_ANY) kind=base==1 || base==0 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
        require(kind==CUGEO_GEOMETRY_CUDA_POINT ? (base==1 || base==0) : base!=1,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "Shapefile shape type is outside the requested geometry kind");
        // Rows: every record, or the caller's device-resident selection
        // (checked on the device: strictly increasing, within the .shx).
        uint64_t rows=entries.size();
        if (input->records) rows=input->record_count;
        else require(!input->record_count,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"record_count without a record selection");
        require(rows<(uint64_t(1)<<56),CUGEO_GEOMETRY_CUDA_CAPACITY,"Shapefile row count exceeds the decoder's 2^56-row domain");
        require(kind==CUGEO_GEOMETRY_CUDA_POINT || rows<CUGEO_GEOMETRY_CUDA_CPP_SHP_SCAN_COUNT_LIMIT,CUGEO_GEOMETRY_CUDA_CAPACITY,
                "Shapefile row count exceeds the decoder's prefix-scan domain");
        require(input->row_status ? input->row_status_bytes==rows : !input->row_status_bytes,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "row_status span must hold exactly one byte per row");
        device_span(c,input->shp,input->shp_bytes);
        if (input->row_status) device_span(c,input->row_status,input->row_status_bytes);
        if (input->records) device_span(c,input->records,mul(rows,8));
        // The .shx entries (offset, content bytes) for the device-side record table.
        std::vector<uint64_t> index(mul(entries.size(),2));
        for (uint64_t i=0;i<entries.size();++i) { index[2*i]=entries[i].offset; index[2*i+1]=entries[i].content_bytes; }
        auto raise_selection=[] {
            throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"Shapefile record selection is not strictly increasing within the .shx");
        };
        // Overlapping records may revisit .shp bytes; their spans together
        // may cover the record area at most once.
        auto admitted=[&](const cugeo_geometry_cuda_cpp_shp_evidence& evidence) { return evidence.spans<=input->shp_bytes-100; };
        auto raise_spans=[] {
            throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY,"Shapefile selected record spans exceed the .shp record area");
        };

        ReadyEvent ready; driver(cuEventRecord(ready.value,input->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
        stats->runtime_baseline=driver_memory().residency();
        AllocationPlan allocation(c,stats);

        // Host: the .shp header, one 100-byte read after the producer is ready.
        {
            uint8_t shp_header[100]={};
            if (input->shp_bytes>=100) {
                Drain drain{c}; download(c,shp_header,input->shp,100); synchronize(c);
                stats->d2h_bytes=add(stats->d2h_bytes,100); stats->scalar_reads=add(stats->scalar_reads,1);
            }
            shp::Header shp_parsed;
            if (const auto rejection=shp::parse_header(input->shp_bytes>=100 ? shp_header : nullptr,input->shp_bytes,shp_parsed,message);
                rejection!=shp::Rejection::kNone)
                raise_rejection(rejection,".shp "+message);
            require(shp_parsed.shape_type==header.shape_type,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,".shp and .shx shape types differ");
        }
        // One decode of the rows, reading the rows null_rows marks as Null
        // records. Under keep_going a failing row ends neither phase, so every
        // row status is final when the pass returns; otherwise the first phase
        // with a failing row raises. report exports the statuses to row_status.
        struct Pass {
            std::unique_ptr<Geometry> geometry;
            std::unique_ptr<Buffer> scratch,polygon_scratch;
            uint32_t* status=nullptr;
            uint64_t error=0; // the failure the decode without keep_going raises
        };
        auto decode=[&](const uint8_t* null_rows,bool keep_going,bool report) {
        Pass pass;
        cugeo_geometry_cuda_cpp_shp_column column{input->shp,input->shp_bytes,nullptr,rows,header.shape_type,uint32_t(base),
                                    shp::has_z(header.shape_type) ? 1u : 0u,shp::is_m(header.shape_type) ? 1u : 0u,
                                    null_rows};
        pass.geometry=std::make_unique<Geometry>(); auto& geometry=pass.geometry; geometry->kind=kind;
        geometry->allocation_evidence=c->owned_evidence();
        geometry->rows=rows; geometry->identity=input->identity;
        auto export_status=[&](const uint32_t* status) {
            if (report && input->row_status)
                launched(cugeo_geometry_cuda_cpp_shp_export_status(status,rows,input->row_status,c->stream,&stats->kernel_launches),
                         "Shapefile row status export launch failed");
        };

        if (kind==CUGEO_GEOMETRY_CUDA_POINT) {
            Layout scratch_layout; const auto re=scratch_layout.slot(mul(rows,24)),sa=scratch_layout.slot(mul(rows,4)),
                ev=scratch_layout.slot(sizeof(cugeo_geometry_cuda_cpp_shp_evidence)),ix=scratch_layout.slot(mul(index.size(),8));
            pass.scratch=std::make_unique<Buffer>(c,scratch_layout.bytes); auto& scratch=*pass.scratch;
            column.records=at<uint64_t>(scratch,re);
            Layout layout; const auto co=layout.slot(mul(rows,32)),st=layout.slot(rows),di=layout.slot(rows);
            geometry->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*geometry->buffer;
            cugeo_geometry_cuda_cpp_shp_evidence evidence{};
            {
                Drain drain{c};
                upload(c,at<uint64_t>(scratch,ix),index.data(),index.size()*8);
                driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(at<uint8_t>(scratch,ev)),0,sizeof(evidence),
                                       static_cast<CUstream>(c->stream)));
                launched(cugeo_geometry_cuda_cpp_shp_select_records(at<uint64_t>(scratch,ix),entries.size(),input->records,rows,
                             input->shp_bytes,at<uint64_t>(scratch,re),at<cugeo_geometry_cuda_cpp_shp_evidence>(scratch,ev),c->stream,
                             &stats->kernel_launches),
                         "Shapefile record table launch failed");
                launched(cugeo_geometry_cuda_cpp_shp_points(&column,at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),
                             at<uint32_t>(scratch,sa),at<cugeo_geometry_cuda_cpp_shp_evidence>(scratch,ev),c->stream,&stats->kernel_launches),
                         "Shapefile point decode launch failed");
                export_status(at<uint32_t>(scratch,sa));
                download(c,&evidence,at<uint8_t>(scratch,ev),sizeof(evidence)); synchronize(c);
            }
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(evidence)); stats->scalar_reads=add(stats->scalar_reads,1);
            if (evidence.selection) raise_selection();
            if (!admitted(evidence)) raise_spans();
            pass.status=at<uint32_t>(scratch,sa); pass.error=evidence.error;
            if (evidence.error && !keep_going) raise_row_error(evidence.error);
            geometry->family_mask=CUGEO_GEOMETRY_CUDA_FAMILY_POINT; geometry->axes_mask=evidence.axes_mask;
            geometry->present_family_mask=evidence.family_mask;
            geometry->present_axes_mask=evidence.present_axes_mask;
            geometry->vertices=rows;
            geometry->points={at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),rows,sx(input->identity)};
            return pass;
        }

        // Regions, phase one: [counts rows+1 | evidence | empty-part count]
        // contiguous so one read returns the totals and the structural
        // evidence, and phase two's one read the evidence and the count.
        uint64_t scan_bytes=0;
        launched(cugeo_geometry_cuda_cpp_shp_scan_scratch(add(rows,1),&scan_bytes,c->stream), "Shapefile prefix-scan query failed");
        const auto counts_bytes=mul(add(rows,1),sizeof(cugeo_geometry_cuda_cpp_shp_counts));
        Layout scratch_layout;
        const auto co_off=scratch_layout.slot(add(counts_bytes,sizeof(WithEmptyParts<cugeo_geometry_cuda_cpp_shp_evidence>))),
            so_off=scratch_layout.slot(mul(rows,sizeof(cugeo_geometry_cuda_cpp_shp_source))),re=scratch_layout.slot(mul(rows,24)),
            sa=scratch_layout.slot(mul(rows,4)),sc=scratch_layout.slot(scan_bytes),ix=scratch_layout.slot(mul(index.size(),8));
        pass.scratch=std::make_unique<Buffer>(c,scratch_layout.bytes); auto& scratch=*pass.scratch;
        column.records=at<uint64_t>(scratch,re);
        auto* counts=at<cugeo_geometry_cuda_cpp_shp_counts>(scratch,co_off);
        auto* evidence_device=reinterpret_cast<cugeo_geometry_cuda_cpp_shp_evidence*>(reinterpret_cast<uint8_t*>(counts)+counts_bytes);
        auto* sources=at<cugeo_geometry_cuda_cpp_shp_source>(scratch,so_off);
        auto* status=at<uint32_t>(scratch,sa);
        pass.status=status;
        struct { cugeo_geometry_cuda_cpp_shp_counts totals; cugeo_geometry_cuda_cpp_shp_evidence evidence; } scanned{};
        static_assert(sizeof(scanned)==sizeof(cugeo_geometry_cuda_cpp_shp_counts)+sizeof(cugeo_geometry_cuda_cpp_shp_evidence),"Shapefile evidence block must be contiguous");
        {
            Drain drain{c};
            upload(c,at<uint64_t>(scratch,ix),index.data(),index.size()*8);
            driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(evidence_device),0,sizeof(cugeo_geometry_cuda_cpp_shp_evidence),
                                   static_cast<CUstream>(c->stream)));
            launched(cugeo_geometry_cuda_cpp_shp_select_records(at<uint64_t>(scratch,ix),entries.size(),input->records,rows,
                         input->shp_bytes,at<uint64_t>(scratch,re),evidence_device,c->stream,&stats->kernel_launches),
                     "Shapefile record table launch failed");
            launched(cugeo_geometry_cuda_cpp_shp_scan_rows(&column,counts,sources,status,evidence_device,c->stream,&stats->kernel_launches),
                     "Shapefile structural scan launch failed");
            launched(cugeo_geometry_cuda_cpp_shp_exclusive_scan(counts,add(rows,1),at<uint8_t>(scratch,sc),scan_bytes,c->stream,
                         &stats->primitive_calls),
                     "Shapefile prefix scan failed");
            download(c,&scanned,counts+rows,sizeof(scanned)); synchronize(c);
            if ((scanned.evidence.selection || admitted(scanned.evidence)) && scanned.evidence.error && !keep_going) {
                export_status(status); synchronize(c);
            }
        }
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(scanned)); stats->scalar_reads=add(stats->scalar_reads,1);
        if (scanned.evidence.selection) raise_selection();
        if (!admitted(scanned.evidence)) raise_spans();
        pass.error=scanned.evidence.error;
        // A record the scan rejects owns no part, ring or vertex and emits as
        // a NULL row, so phase two runs over any column.
        if (scanned.evidence.error && !keep_going) raise_row_error(scanned.evidence.error);
        const uint64_t rings=scanned.totals.rings,vertices=scanned.totals.vertices;
        const bool polygons=base==5;
        require(rings<=INT64_MAX && vertices<=INT64_MAX,CUGEO_GEOMETRY_CUDA_CAPACITY,"Shapefile extent exceeds signed index domain");
        require(!polygons || add(rings,1)<CUGEO_GEOMETRY_CUDA_CPP_SHP_SCAN_COUNT_LIMIT,CUGEO_GEOMETRY_CUDA_CAPACITY,
                "Shapefile ring count exceeds the decoder's prefix-scan domain");
        // Polygon parts are decided on the device; rings bound them.
        const uint64_t part_capacity=polygons ? rings : scanned.totals.parts;
        Layout layout; const auto co=layout.slot(mul(vertices,32)),st=layout.slot(rows),di=layout.slot(rows),fa=layout.slot(rows);
        const auto rp=layout.slot(mul(add(rows,1),8)),pr=layout.slot(mul(add(part_capacity,1),8)),rc=layout.slot(mul(add(rings,1),8));
        geometry->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*geometry->buffer;
        uint64_t polygon_bytes=0;
        if (polygons)
            launched(cugeo_geometry_cuda_cpp_shp_polygon_scratch(rows,rings,&polygon_bytes,c->stream),
                     "Shapefile polygon scratch query failed");
        pass.polygon_scratch=std::make_unique<Buffer>(c,polygon_bytes); auto& polygon_scratch=*pass.polygon_scratch;
        WithEmptyParts<cugeo_geometry_cuda_cpp_shp_evidence> emitted{};
        auto& evidence=emitted.packet;
        {
            Drain drain{c};
            if (polygons)
                launched(cugeo_geometry_cuda_cpp_shp_emit_polygons(&column,counts,sources,at<double>(output,co),at<uint8_t>(output,st),
                             at<uint8_t>(output,di),at<uint8_t>(output,fa),at<uint64_t>(output,rp),at<uint64_t>(output,pr),
                             at<uint64_t>(output,rc),rings,vertices,polygon_scratch.address,polygon_bytes,
                             CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT,CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT,status,evidence_device,
                             c->stream,&stats->kernel_launches,&stats->primitive_calls),
                         "Shapefile polygon decode launch failed");
            else
                launched(cugeo_geometry_cuda_cpp_shp_emit_lines(&column,counts,sources,at<double>(output,co),at<uint8_t>(output,st),
                             at<uint8_t>(output,di),at<uint8_t>(output,fa),at<uint64_t>(output,rp),at<uint64_t>(output,pr),
                             scanned.totals.parts,at<uint64_t>(output,rc),rings,vertices,status,evidence_device,c->stream,
                             &stats->kernel_launches),
                         "Shapefile region decode launch failed");
            // A polygon file's parts are known on the device only once its
            // rings are assigned (evidence parts); part_capacity bounds them.
            count_empty_parts(c,at<uint64_t>(output,pr),part_capacity,empty_parts_after(evidence_device),stats,
                              polygons ? &evidence_device->parts : nullptr);
            export_status(status);
            download(c,&emitted,evidence_device,sizeof(emitted)); synchronize(c);
        }
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(emitted)); stats->scalar_reads=add(stats->scalar_reads,1);
        if (!pass.error) pass.error=evidence.error;
        if (evidence.error && !keep_going) raise_row_error(evidence.error);
        const uint64_t parts=polygons ? evidence.parts : scanned.totals.parts;
        geometry->empty_parts=emitted.empty_parts;
        // No present row keeps the family default of the file's type.
        geometry->family_mask=evidence.family_mask ? evidence.family_mask :
            1u<<(cugeo_geometry_cuda_cpp_shp_default_family(uint32_t(base))-1);
        geometry->axes_mask=evidence.axes_mask;
        geometry->present_family_mask=evidence.family_mask;
        geometry->present_axes_mask=evidence.present_axes_mask;
        geometry->parts=parts; geometry->rings=rings; geometry->vertices=vertices;
        geometry->zones={at<double>(output,co),at<uint64_t>(output,rp),at<uint64_t>(output,pr),at<uint64_t>(output,rc),
            at<uint8_t>(output,st),at<uint8_t>(output,fa),at<uint8_t>(output,di),nullptr,nullptr,rows,parts,rings,vertices,
            sx(input->identity)};
        return pass;
        };
        const bool admit=(input->flags&CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED)!=0;
        auto pass=decode(nullptr,admit,true);
        std::unique_ptr<Buffer> malformed;
        if (pass.error) {
            // Under the flag the malformed records decode again as Null
            // records, so the geometry and its facts are those of the rows
            // without them; a record over a hole-assignment work bound fails
            // that decode. row_status keeps every row's own status.
            const auto rejected=pass.error;
            malformed=std::make_unique<Buffer>(c,rows);
            {
                Drain admit_drain{c};
                launched(cugeo_geometry_cuda_cpp_shp_malformed_rows(pass.status,rows,at<uint8_t>(*malformed,0),c->stream,
                             &stats->kernel_launches),
                         "Shapefile malformed-row mask launch failed");
                admit_drain.retire();
            }
            pass=Pass{};
            pass=decode(at<uint8_t>(*malformed,0),false,false);
            if (d) describe(rejected,d->message,sizeof(d->message));
        }
        stats->retained_bytes=pass.geometry->buffer->bytes;
        stats->scratch_bytes=pin_bytes({pass.scratch.get(),pass.polygon_scratch.get(),malformed.get()});
        stats->context_owned_device_bytes=
            c->owned-reclaimable_bytes({pass.scratch.get(),pass.polygon_scratch.get(),malformed.get()});
        stats->observed_peak=driver_memory().residency();
        *out=pass.geometry.release();
    });
}
}
