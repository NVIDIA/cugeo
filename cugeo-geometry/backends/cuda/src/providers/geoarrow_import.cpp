// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native GeoArrow import through the Arrow C Data/C Device interfaces. The host
// recognizer validates the ArrowSchema/ArrowDeviceArray pair and flattens it
// into one private column plan; device kernels (io/geoarrow_import.cu) adapt
// it into the provider's normalized layout. geoarrow.wkb is routed to the WKB
// decoder through decode_wkb_seam(), the only place this file depends on the
// WKB column descriptor.
#include "cuda_cpp_internal.hpp"
#include "../io/geoarrow_import.h"
#include "../io/geoarrow_schema.hpp"
#include <cuda.h>
#include <cstdio>
#include <cstring>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
using geoarrow::Recognized;

cugeo_geometry_cuda_rt_identity sx(const cugeo_geometry_cuda_geometry_identity& x) { return {x.hi,x.lo,x.assurance_hi,x.assurance_lo,x.assurance,x.srid,x.srid_mode}; }

// The single dependency on the WKB decoder's column descriptor. The provider
// stream has already waited for the producer's readiness event, so it is the
// decode's producer stream.
cugeo_geometry_cuda_status decode_wkb_seam(Context* c,const Recognized& in,uint32_t kind,const cugeo_geometry_cuda_geometry_identity& identity,
                             uint64_t payload_bytes,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    cugeo_geometry_cuda_cuda_wkb_column_desc wkb=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    wkb.kind=kind; wkb.flags=in.wkb_width==8 ? CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 : 0u;
    wkb.rows=in.column.rows; wkb.payload_bytes=payload_bytes; wkb.payload=in.wkb_payload;
    wkb.offsets=static_cast<const int32_t*>(in.wkb_offsets); wkb.offsets_bytes=(in.column.rows+1)*in.wkb_width;
    if (in.column.validity) {
        wkb.validity=in.column.validity; wkb.validity_bit_offset=in.column.validity_bit_offset;
        wkb.validity_bytes=(in.column.validity_bit_offset+in.column.rows+7)/8;
        wkb.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
    } else wkb.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;
    wkb.identity=identity; wkb.cuda_context=c->context;
    wkb.producer_stream=static_cast<CUstream>(c->stream); wkb.device_ordinal=c->options.device_ordinal;
    return geometry_decode_wkb(c,&wkb,out,stats,d);
}

void import_wkb_ordered(Context* c,const cugeo_geometry_cuda_cuda_geoarrow_desc* input,const Recognized& in,
                        void** out,cugeo_geometry_cuda_stats* stats) {
    const auto rows=in.column.rows,capacity=input->wkb_payload_bytes;
    stats->runtime_baseline=c->residency();AllocationPlan allocation(c,stats);
    require(rows<(uint64_t(1)<<56),CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB row count exceeds stream outcome domain");
    device_span(c,in.wkb_payload,capacity);
    auto g=std::make_unique<Geometry>();
    g->storage=Geometry::Storage::Wkb; g->kind=CUGEO_GEOMETRY_CUDA_WKB; g->rows=rows; g->identity=input->identity;
    g->family_mask=g->present_family_mask=127; g->axes_mask=g->present_axes_mask=15;
    g->allocation_evidence=c->owned_evidence();
    Layout layout;
    const auto offsets=layout.slot(mul(add(rows,1),8)),payload=layout.slot(capacity),states=layout.slot(rows),
        dimensions=layout.slot(rows),families=layout.slot(rows);
    g->buffer=std::make_unique<Buffer>(c,layout.bytes);
    Layout work;
    const auto status_offset=work.slot(sizeof(cugeo_geometry_cuda_cpp_wkb_status)),row_status_offset=work.slot(rows),failure_offset=work.slot(8);
    g->evidence=std::make_unique<Buffer>(c,work.bytes);
    auto* status=at<cugeo_geometry_cuda_cpp_wkb_status>(*g->evidence,status_offset);
    auto* row_status=at<uint8_t>(*g->evidence,row_status_offset);
    auto* failure=at<uint64_t>(*g->evidence,failure_offset);
    cugeo_geometry_cuda_cpp_wkb_view view{};
    view.rows=rows; view.offsets=at<int64_t>(*g->buffer,offsets); view.offsets_bytes=mul(add(rows,1),8);
    view.payload=at<uint8_t>(*g->buffer,payload); view.payload_bytes=capacity;
    view.states=at<uint8_t>(*g->buffer,states); view.states_bytes=rows;
    view.dimensions=at<uint8_t>(*g->buffer,dimensions); view.dimensions_bytes=rows;
    view.families=at<uint8_t>(*g->buffer,families); view.families_bytes=rows;
    view.failure=failure;
    auto* stream=static_cast<CUstream>(c->stream);
    Drain drain{c};
    driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(failure),0,8,stream));
    if (capacity) driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(view.payload),
                                         reinterpret_cast<CUdeviceptr>(in.wkb_payload),capacity,stream));
    launched(cugeo_geometry_cuda_cpp_wkb_status_init(status,c->stream,&stats->kernel_launches),"WKB import status init failed");
    launched(cugeo_geometry_cuda_cpp_wkb_scan_states(view.payload,capacity,in.wkb_offsets,in.wkb_width,in.column.validity,
             in.column.validity_bit_offset,rows,input->identity.srid,0,status,row_status,
             const_cast<uint8_t*>(view.states),const_cast<uint8_t*>(view.families),nullptr,c->stream,&stats->kernel_launches,input->kind),
             "WKB import state scan failed");
    launched(cugeo_geometry_cuda_cpp_wkb_import_facts(view,in.wkb_offsets,in.wkb_width,row_status,failure,c->stream,
                                      &stats->kernel_launches),"WKB import facts failed");
    driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(input->failure),reinterpret_cast<CUdeviceptr>(failure),8,stream));
    cugeo_geometry_cuda_cpp_wkb_summary bounds{}; bounds.root_facts=127; bounds.axes_mask=bounds.present_axes=15;
    bounds.fields=bounds.max_fields=capacity/4;
    g->wkb=std::make_unique<Geometry::Wkb>(Geometry::Wkb{view,bounds}); g->import_failure=failure;
    g->completion.record(c); driver(cuStreamWaitEvent(input->stream,g->completion.value,0));
    drain.deferred();
    stats->retained_bytes=add(g->buffer->bytes,g->evidence->bytes); stats->context_owned_device_bytes=c->owned;
    stats->observed_peak=c->observed_residency();
    *out=g.release();
}

// Proves every nested validity bitmap of unknown null count all-valid on the
// device, recording a nested null in the failure slot error.
void check_nested_validity(Context* c,const Recognized& recognized,uint64_t* error,cugeo_geometry_cuda_stats* stats) {
    const auto& unknown=recognized.unknown_validity;
    for (unsigned i=0;i<unknown.count;++i) {
        const auto& bitmap=unknown.items[i];
        launched(cugeo_geometry_cuda_cpp_geoarrow_check_all_valid(bitmap.bits,bitmap.bit_offset,bitmap.length,error,c->stream,
                     &stats->kernel_launches),
                 "GeoArrow validity check launch failed");
    }
}

// The stream-ordered import (geometry_import.h): the blocking import's passes,
// sized from the array's child lengths, the failure slot copied to the
// caller's word, and the caller's stream ordered after the work. The geometry
// keeps the scratch holding its failure slot.
void import_ordered(Context* c,const cugeo_geometry_cuda_cuda_geoarrow_desc* input,const Recognized& recognized,uint32_t kind,
                    void** out,cugeo_geometry_cuda_stats* stats) {
    const auto& col=recognized.column; const uint64_t rows=col.rows;
    stats->runtime_baseline=driver_memory().residency();
    AllocationPlan allocation(c,stats);
    auto geometry=std::make_unique<Geometry>(); geometry->kind=kind;
    geometry->family_mask=1u<<(col.family-1); geometry->axes_mask=1u<<col.dimension;
    if (recognized.present) {
        geometry->present_family_mask=geometry->family_mask; geometry->present_axes_mask=geometry->axes_mask;
    }
    geometry->allocation_evidence=c->owned_evidence();
    geometry->rows=rows; geometry->identity=input->identity;
    // A row's members, rings and coordinates lie in its level's child range,
    // and consecutive rows' ranges are disjoint, so each child's length bounds
    // the total the rows reach. Every Multi part may be ringless (an EMPTY
    // member), so empty_parts is the part bound, which a stream-ordered WKB
    // export reads as the presence of ringless parts.
    const auto* lengths=col.lengths;
    uint64_t parts=0,rings=0,vertices=rows;
    switch (kind==CUGEO_GEOMETRY_CUDA_POINT ? 1u : col.family) {
    case 1: break;
    case 2: parts=rings=rows; vertices=lengths[0]; break;
    case 3: parts=rows; rings=lengths[0]; vertices=lengths[1]; break;
    case 4: parts=rings=vertices=lengths[0]; break;
    case 5: parts=rings=lengths[0]; vertices=lengths[1]; break;
    default: parts=lengths[0]; rings=lengths[1]; vertices=lengths[2]; break;
    }
    require(parts<=INT64_MAX && rings<=INT64_MAX && vertices<=INT64_MAX,CUGEO_GEOMETRY_CUDA_CAPACITY,
            "GeoArrow extent exceeds signed index domain");
    if (kind!=CUGEO_GEOMETRY_CUDA_POINT && col.family>=4) geometry->empty_parts=parts;
    auto* stream=static_cast<CUstream>(c->stream);
    if (kind==CUGEO_GEOMETRY_CUDA_POINT) {
        Layout layout; const auto co=layout.slot(mul(rows,32)),st=layout.slot(rows),di=layout.slot(rows);
        geometry->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*geometry->buffer;
        geometry->evidence=std::make_unique<Buffer>(c,8); auto* error=at<uint64_t>(*geometry->evidence,0);
        Drain drain{c};
        driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(error),0,8,stream));
        check_nested_validity(c,recognized,error,stats);
        launched(cugeo_geometry_cuda_cpp_geoarrow_points(&col,at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),
                     error,c->stream,&stats->kernel_launches),
                 "GeoArrow point import launch failed");
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(input->failure),reinterpret_cast<CUdeviceptr>(error),8,
                                 stream));
        {
            Event done; driver(cuEventRecord(done.value,stream));
            driver(cuStreamWaitEvent(input->stream,done.value,0));
        }
        drain.deferred();
        geometry->vertices=rows; geometry->import_failure=error;
        geometry->points={at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),rows,sx(input->identity)};
    } else {
        uint64_t scan_bytes=0;
        launched(cugeo_geometry_cuda_cpp_geoarrow_scan_scratch(add(rows,1),&scan_bytes,c->stream),
                 "GeoArrow prefix-scan query failed");
        Layout scratch_layout; const auto counts_bytes=mul(add(rows,1),sizeof(cugeo_geometry_cuda_cpp_geoarrow_counts));
        const auto counts_offset=scratch_layout.slot(add(counts_bytes,8)),sources_offset=scratch_layout.slot(mul(rows,8)),
            scan_offset=scratch_layout.slot(scan_bytes),gate_offset=scratch_layout.slot(8);
        Layout layout; const auto co=layout.slot(mul(vertices,32)),st=layout.slot(rows),di=layout.slot(rows),fa=layout.slot(rows);
        const auto rp=layout.slot(mul(add(rows,1),8)),pr=layout.slot(mul(add(parts,1),8)),rc=layout.slot(mul(add(rings,1),8));
        geometry->evidence=std::make_unique<Buffer>(c,scratch_layout.bytes); auto& scratch=*geometry->evidence;
        geometry->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*geometry->buffer;
        auto* counts=at<cugeo_geometry_cuda_cpp_geoarrow_counts>(scratch,counts_offset);
        auto* error=reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(counts)+counts_bytes);
        auto* sources=at<uint64_t>(scratch,sources_offset);
        Drain drain{c};
        driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(error),0,8,stream));
        check_nested_validity(c,recognized,error,stats);
        launched(cugeo_geometry_cuda_cpp_geoarrow_scan_rows(&col,counts,sources,error,c->stream,&stats->kernel_launches),
                 "GeoArrow structural scan launch failed");
        launched(cugeo_geometry_cuda_cpp_geoarrow_exclusive_scan(counts,add(rows,1),at<uint8_t>(scratch,scan_offset),scan_bytes,c->stream,
                     &stats->primitive_calls),
                 "GeoArrow prefix scan failed");
        // After a scan failure the counts may exceed the bounds the outputs
        // are sized by; the emit passes read this copy of the slot and then
        // write nothing out of bounds.
        auto* gate=at<uint64_t>(scratch,gate_offset);
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(gate),reinterpret_cast<CUdeviceptr>(error),8,stream));
        launched(cugeo_geometry_cuda_cpp_geoarrow_emit_regions(&col,counts,sources,at<double>(output,co),at<uint8_t>(output,st),
                     at<uint8_t>(output,di),at<uint8_t>(output,fa),at<uint64_t>(output,rp),at<uint64_t>(output,pr),
                     at<uint64_t>(output,rc),col.family==4 ? parts : vertices,gate,error,c->stream,
                     &stats->kernel_launches),
                 "GeoArrow region import launch failed");
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(input->failure),reinterpret_cast<CUdeviceptr>(error),8,
                                 stream));
        {
            Event done; driver(cuEventRecord(done.value,stream));
            driver(cuStreamWaitEvent(input->stream,done.value,0));
        }
        drain.deferred();
        geometry->parts=parts; geometry->rings=rings; geometry->vertices=vertices; geometry->import_failure=error;
        geometry->zones={at<double>(output,co),at<uint64_t>(output,rp),at<uint64_t>(output,pr),at<uint64_t>(output,rc),
            at<uint8_t>(output,st),at<uint8_t>(output,fa),at<uint8_t>(output,di),nullptr,nullptr,rows,parts,rings,vertices,
            sx(input->identity)};
    }
    stats->retained_bytes=add(geometry->buffer->bytes,geometry->evidence->bytes);
    stats->context_owned_device_bytes=c->owned;
    stats->observed_peak=driver_memory().residency();
    *out=geometry.release();
}
}

void raise_geoarrow_failure(uint64_t slot) {
    const auto packed=~slot; const auto code=unsigned(packed&0xff);
    if (code==CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_NESTED_NULL)
        throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nested GeoArrow arrays must not contain nulls");
    static const char* reasons[]={"malformed row","invalid or out-of-range offsets","coordinate sequence is too short",
        "ring is not XY-closed","non-finite coordinate","ambiguous empty Point"};
    char message[160];
    std::snprintf(message,sizeof(message),"invalid GeoArrow row %llu: %s",static_cast<unsigned long long>(packed>>8),
                  code<sizeof(reasons)/sizeof(*reasons) ? reasons[code] : reasons[0]);
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,message);
}

cugeo_geometry_cuda_status geometry_import_arrow(void* context,const cugeo_geometry_cuda_cuda_geoarrow_desc* input,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    Recognized recognized; bool route_wkb=false; uint64_t payload_bytes=0;
    auto* c=static_cast<Context*>(context);
    const bool ordered=input->stream!=nullptr;
    const auto status=guarded(d,[&] {
        Scope scope(c);
        assurance(input->identity);
        if (ordered) {
            stream_owner(c,input->stream);
            require(input->failure && reinterpret_cast<uintptr_t>(input->failure)%8==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "a stream-ordered GeoArrow import needs an 8-byte aligned failure word");
            device_span(c,input->failure,8);
        } else {
            require(!input->failure,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"a GeoArrow import failure word needs a stream");
        }
        const auto& schema=*input->schema; const auto& device=*input->array; const auto& array=device.array;
        require(schema.release && array.release,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"released ArrowSchema or ArrowArray");
        require(device.device_type==ARROW_DEVICE_CUDA,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"GeoArrow import requires ARROW_DEVICE_CUDA memory");
        require(device.device_id==c->options.device_ordinal,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"GeoArrow array belongs to another CUDA device");
        for (auto word:device.reserved) require(word==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero ArrowDeviceArray reserved field");
        try { recognized=geoarrow::recognize(schema,array); }
        catch (const geoarrow::Reject& reject) { throw Failure(reject.status,reject.message); }
        require((recognized.wkb && !ordered) || input->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"this Arrow import carries no observed per-value label span");
        require(!input->wkb_payload_bytes || (ordered && recognized.wkb),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "a WKB payload capacity requires a stream-ordered WKB import");
        const auto& spans=recognized.spans;
        const auto& col=recognized.column;
        const uint32_t kind=recognized.wkb ? input->kind : col.family==1 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
        require(recognized.wkb || input->kind==CUGEO_GEOMETRY_CUDA_ANY || input->kind==kind,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "GeoArrow family is outside the requested geometry kind");
        require(col.family==1 || recognized.wkb || col.rows<CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_SCAN_COUNT_LIMIT,CUGEO_GEOMETRY_CUDA_CAPACITY,
                "GeoArrow region row count exceeds the importer's prefix-scan domain");
        for (unsigned i=0;i<spans.count;++i) device_span(c,spans.items[i].pointer,spans.items[i].bytes);
        if (ordered) {
            Event entry; driver(cuEventRecord(entry.value,input->stream));
            driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),entry.value,0));
        }
        if (device.sync_event)
            driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),*static_cast<CUevent const*>(device.sync_event),0));
        if (ordered) {
            if (recognized.wkb) import_wkb_ordered(c,input,recognized,out,stats);
            else import_ordered(c,input,recognized,kind,out,stats);
            return;
        }
        if (recognized.unknown_validity.count) {
            // Nested bitmaps with null_count == -1 must prove all-valid.
            Buffer flag(c,8); uint64_t invalid=0;
            {
                Drain drain{c};
                driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(flag.address),0,8,static_cast<CUstream>(c->stream)));
                check_nested_validity(c,recognized,at<uint64_t>(flag,0),stats);
                download(c,&invalid,flag.address,8); synchronize(c);
            }
            stats->d2h_bytes=add(stats->d2h_bytes,8); stats->scalar_reads=add(stats->scalar_reads,1);
            if (invalid) raise_geoarrow_failure(invalid);
        }
        if (recognized.wkb) {
            // Arrow carries no data-buffer length: the last offset bounds the
            // payload, and the decoder checks every row against it.
            if (col.rows) {
                int64_t last=0; const auto* end=static_cast<const uint8_t*>(recognized.wkb_offsets)+col.rows*recognized.wkb_width;
                if (recognized.wkb_width==8) { download(c,&last,end,8); synchronize(c); }
                else { int32_t narrow=0; download(c,&narrow,end,4); synchronize(c); last=narrow; }
                require(last>=0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"negative GeoArrow WKB offset");
                payload_bytes=uint64_t(last);
                if (payload_bytes) device_span(c,recognized.wkb_payload,payload_bytes);
            }
            route_wkb=true; return;
        }
        stats->runtime_baseline=driver_memory().residency();
        AllocationPlan allocation(c,stats);
        const uint64_t rows=col.rows;
        auto geometry=std::make_unique<Geometry>(); geometry->kind=kind;
        geometry->family_mask=1u<<(col.family-1); geometry->axes_mask=1u<<col.dimension;
        if (recognized.present) {
            geometry->present_family_mask=geometry->family_mask; geometry->present_axes_mask=geometry->axes_mask;
        }
        geometry->allocation_evidence=c->owned_evidence();
        geometry->rows=rows; geometry->identity=input->identity;
        if (kind==CUGEO_GEOMETRY_CUDA_POINT) {
            Layout layout; const auto co=layout.slot(mul(rows,32)),st=layout.slot(rows),di=layout.slot(rows);
            geometry->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*geometry->buffer;
            Buffer scratch(c,8); uint64_t error=0;
            {
                Drain drain{c};
                driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(scratch.address),0,8,static_cast<CUstream>(c->stream)));
                launched(cugeo_geometry_cuda_cpp_geoarrow_points(&col,at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),
                             at<uint64_t>(scratch,0),c->stream,&stats->kernel_launches),
                         "GeoArrow point import launch failed");
                download(c,&error,scratch.address,8); synchronize(c);
            }
            stats->d2h_bytes=add(stats->d2h_bytes,8); stats->scalar_reads=add(stats->scalar_reads,1);
            if (error) raise_geoarrow_failure(error);
            geometry->vertices=rows;
            geometry->points={at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),rows,sx(input->identity)};
            stats->retained_bytes=output.bytes; stats->scratch_bytes=pin_bytes({&scratch});
            stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&scratch});
            stats->observed_peak=driver_memory().residency();
            *out=geometry.release(); return;
        }
        // Phase one: [counts rows+1 | error | empty-part count] (contiguous:
        // one read returns the totals and the structural evidence, and phase
        // two's one read the error and the count) | sources | CUB temp.
        uint64_t scan_bytes=0;
        launched(cugeo_geometry_cuda_cpp_geoarrow_scan_scratch(add(rows,1),&scan_bytes,c->stream),
                 "GeoArrow prefix-scan query failed");
        Layout scratch_layout; const auto counts_bytes=mul(add(rows,1),sizeof(cugeo_geometry_cuda_cpp_geoarrow_counts));
        const auto counts_offset=scratch_layout.slot(add(counts_bytes,sizeof(WithEmptyParts<uint64_t>))),
            sources_offset=scratch_layout.slot(mul(rows,8)),scan_offset=scratch_layout.slot(scan_bytes);
        Buffer scratch(c,scratch_layout.bytes);
        auto* counts=at<cugeo_geometry_cuda_cpp_geoarrow_counts>(scratch,counts_offset);
        auto* error=reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(counts)+counts_bytes);
        auto* sources=at<uint64_t>(scratch,sources_offset);
        struct { cugeo_geometry_cuda_cpp_geoarrow_counts totals; uint64_t error; } evidence{};
        static_assert(sizeof(evidence)==sizeof(cugeo_geometry_cuda_cpp_geoarrow_counts)+8,"GeoArrow evidence block must be contiguous");
        {
            Drain scan_drain{c};
            driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(error),0,8,static_cast<CUstream>(c->stream)));
            launched(cugeo_geometry_cuda_cpp_geoarrow_scan_rows(&col,counts,sources,error,c->stream,&stats->kernel_launches),
                     "GeoArrow structural scan launch failed");
            launched(cugeo_geometry_cuda_cpp_geoarrow_exclusive_scan(counts,add(rows,1),at<uint8_t>(scratch,scan_offset),scan_bytes,c->stream,
                         &stats->primitive_calls),
                     "GeoArrow prefix scan failed");
            download(c,&evidence,counts+rows,sizeof(evidence)); synchronize(c);
        }
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(evidence)); stats->scalar_reads=add(stats->scalar_reads,1);
        if (evidence.error) raise_geoarrow_failure(evidence.error);
        const uint64_t parts=evidence.totals.parts,rings=evidence.totals.rings,vertices=evidence.totals.vertices;
        require(parts<=INT64_MAX && rings<=INT64_MAX && vertices<=INT64_MAX,CUGEO_GEOMETRY_CUDA_CAPACITY,"GeoArrow extent exceeds signed index domain");
        geometry->parts=parts; geometry->rings=rings; geometry->vertices=vertices;
        Layout layout; const auto co=layout.slot(mul(vertices,32)),st=layout.slot(rows),di=layout.slot(rows),fa=layout.slot(rows);
        const auto rp=layout.slot(mul(add(rows,1),8)),pr=layout.slot(mul(add(parts,1),8)),rc=layout.slot(mul(add(rings,1),8));
        geometry->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*geometry->buffer;
        WithEmptyParts<uint64_t> emitted{};
        {
            Drain emit_drain{c};
            launched(cugeo_geometry_cuda_cpp_geoarrow_emit_regions(&col,counts,sources,at<double>(output,co),at<uint8_t>(output,st),
                         at<uint8_t>(output,di),at<uint8_t>(output,fa),at<uint64_t>(output,rp),at<uint64_t>(output,pr),
                         at<uint64_t>(output,rc),col.family==4 ? parts : vertices,nullptr,error,c->stream,
                         &stats->kernel_launches),
                     "GeoArrow region import launch failed");
            count_empty_parts(c,at<uint64_t>(output,pr),parts,empty_parts_after(error),stats);
            download(c,&emitted,error,sizeof(emitted));
            synchronize(c);
        }
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(emitted)); stats->scalar_reads=add(stats->scalar_reads,1);
        if (emitted.packet) raise_geoarrow_failure(emitted.packet);
        geometry->empty_parts=emitted.empty_parts;
        geometry->zones={at<double>(output,co),at<uint64_t>(output,rp),at<uint64_t>(output,pr),at<uint64_t>(output,rc),
            at<uint8_t>(output,st),at<uint8_t>(output,fa),at<uint8_t>(output,di),nullptr,nullptr,rows,parts,rings,vertices,
            sx(input->identity)};
        stats->retained_bytes=output.bytes; stats->scratch_bytes=pin_bytes({&scratch});
        stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&scratch});
        stats->observed_peak=driver_memory().residency();
        *out=geometry.release();
    });
    if (status || !route_wkb) return status;
    // Arrow permits a zero-length array to omit its offsets buffer; the
    // decoder's descriptor always carries rows+1 offsets, so supply one zero
    // offset, ordered before the decode on the provider stream.
    std::unique_ptr<Buffer> zero_offset;
    if (!recognized.wkb_offsets) {
        const auto zero_status=guarded(d,[&] {
            Scope scope(c);
            zero_offset=std::make_unique<Buffer>(c,8);
            driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(zero_offset->address),0,8,static_cast<CUstream>(c->stream)));
        });
        if (zero_status) return zero_status;
        recognized.wkb_offsets=zero_offset->address;
    }
    return decode_wkb_seam(c,recognized,input->kind,input->identity,payload_bytes,out,stats,d);
}
}
