// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FlatGeobuf geometry decode. The caller parses the file header and selects
// the features (a full scan, or a packed Hilbert R-tree search); the device
// kernels (io/flatgeobuf_decode.cu) verify every selected Feature FlatBuffer
// and gather it into the provider's normalized layout.
#include "cuda_cpp_internal.hpp"
#include "../geometry/region_layout.h"
#include "../io/flatgeobuf_decode.h"
#include <cuda.h>
#include <cstdio>
#include <cstring>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

cugeo_geometry_cuda_rt_identity sx(const cugeo_geometry_cuda_geometry_identity& x) { return {x.hi,x.lo,x.assurance_hi,x.assurance_lo,x.assurance,x.srid}; }

struct ReadyEvent {
    CUevent value=nullptr;
    ReadyEvent() { driver(cuEventCreate(&value,CU_EVENT_DISABLE_TIMING)); }
    ~ReadyEvent() { if (value) cuEventDestroy(value); }
};

bool unsupported(unsigned code) {
    return code==CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_TYPE || code==CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_ORDINATE ||
           code==CUGEO_GEOMETRY_CUDA_FGB_ROW_FAMILY_NOT_REQUESTED;
}
// A failure CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED does not read as a NULL row.
bool refused(unsigned code) { return unsupported(code) || code==CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY; }

// The diagnostic of a decode that fails on the packed failure word.
void describe(uint64_t packed_complement,char* message,size_t bytes) {
    const auto packed=~packed_complement; const auto code=unsigned(packed&0xff);
    const char* reason="malformed feature";
    switch (code) {
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_FEATURE_BOUNDS: reason="feature size prefix or extent lies outside the features buffer"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER: reason="FlatBuffer offset, vtable or vector lies outside the feature"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_GEOMETRY_TYPE: reason="geometry type disagrees with the header or is missing"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_TYPE: reason="unsupported geometry type (GeometryCollection, curve or surface)"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES: reason="xy, z or m length disagrees with the coordinate count or header"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_ORDINATE: reason="t or tm ordinates are unsupported"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS: reason="ends are not increasing, do not end at the coordinate count, or are misplaced"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS: reason="parts outside MultiPolygon, nested, or not Polygon"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_TOO_FEW_POINTS: reason="line has fewer than 2 or ring fewer than 4 coordinates"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_RING_NOT_CLOSED: reason="ring is not XY-closed"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE: reason="non-finite X or Y"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_FAMILY_NOT_REQUESTED: reason="geometry family is outside the requested kind"; break;
    case CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY: reason="MultiPolygon parts exceed the feature's decode budget"; break;
    default: break;
    }
    std::snprintf(message,bytes,"invalid FlatGeobuf row %llu: %s",static_cast<unsigned long long>(packed>>8),reason);
}

void raise_row_error(uint64_t packed_complement) {
    char message[192];
    describe(packed_complement,message,sizeof(message));
    const auto code=unsigned(~packed_complement&0xff);
    throw Failure(code==CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY ? CUGEO_GEOMETRY_CUDA_CAPACITY : unsupported(code) ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED :
                  CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,message);
}
}

cugeo_geometry_cuda_status geometry_decode_flatgeobuf(void* context,const cugeo_geometry_cuda_cuda_flatgeobuf_desc* input,void** out,cugeo_geometry_cuda_stats* stats,
                                        cugeo_geometry_cuda_diagnostic* d) noexcept {
    auto* c=static_cast<Context*>(context);
    return guarded(d,[&] {
        Scope scope(c);
        require(input->device_ordinal==c->options.device_ordinal && input->cuda_context==c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"FlatGeobuf context/device mismatch");
        stream_owner(c,input->producer_stream); assurance(input->identity);
        require(input->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "this descriptor supplies one uniform SRID and no per-value label span");
        require(input->geometry_type<=6,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "FlatGeobuf header geometry type is not Unknown, Point, LineString, Polygon or a Multi of them");
        require(input->dimension<=CUGEO_GEOMETRY_CUDA_XYZM,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"FlatGeobuf dimension is not XY, XYZ, XYM or XYZM");
        if (input->source_srid!=0 && input->source_srid!=input->identity.srid) {
            char message[160];
            std::snprintf(message,sizeof(message),"FlatGeobuf CRS SRID %d differs from the requested SRID %d",
                          int(input->source_srid),int(input->identity.srid));
            throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,message);
        }
        const uint64_t rows=input->rows;
        require(rows<(uint64_t(1)<<56),CUGEO_GEOMETRY_CUDA_CAPACITY,"FlatGeobuf row count exceeds the decoder's 2^56-row domain");
        require(rows<CUGEO_GEOMETRY_CUDA_CPP_FGB_SCAN_COUNT_LIMIT,CUGEO_GEOMETRY_CUDA_CAPACITY,"FlatGeobuf row count exceeds the decoder's prefix-scan domain");
        require(input->features_bytes<(uint64_t(1)<<62),CUGEO_GEOMETRY_CUDA_CAPACITY,"FlatGeobuf feature bytes exceed the decoder's domain");
        require(!rows || (input->feature_offsets && reinterpret_cast<uintptr_t>(input->feature_offsets)%8==0),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing or misaligned FlatGeobuf feature offsets");
        require(!input->features_bytes || input->features,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing FlatGeobuf feature bytes");
        require(input->row_status ? input->row_status_bytes==rows : !input->row_status_bytes,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "row_status span must hold exactly one byte per row");
        // The header decides the layout unless it is Unknown under CUGEO_GEOMETRY_CUDA_ANY.
        uint32_t kind=input->kind;
        if (input->geometry_type) {
            const uint32_t fixed=input->geometry_type==1 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
            require(kind==CUGEO_GEOMETRY_CUDA_ANY || kind==fixed,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"FlatGeobuf geometry type is outside the requested geometry kind");
            kind=fixed;
        }
        if (input->features_bytes) device_span(c,input->features,input->features_bytes);
        if (rows) device_span(c,input->feature_offsets,mul(rows,8));
        if (input->row_status) device_span(c,input->row_status,input->row_status_bytes);

        ReadyEvent ready; driver(cuEventRecord(ready.value,input->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
        stats->runtime_baseline=driver_memory().residency();
        AllocationPlan allocation(c,stats);
        // One decode of the rows, reading the rows null_rows marks as features
        // without a geometry. It returns at the first phase with a failing row,
        // without the geometry, and exports the statuses of the rows null_rows
        // does not mark.
        struct Pass {
            std::unique_ptr<Geometry> geometry;
            std::unique_ptr<Buffer> scratch,sources;
            uint32_t* status=nullptr;
            uint64_t error=0;
        };
        auto decode=[&](const uint8_t* null_rows) {
        Pass pass;
        const cugeo_geometry_cuda_cpp_fgb_column column{input->features,input->features_bytes,input->feature_offsets,rows,
                                          input->geometry_type,input->dimension,input->kind,0,null_rows};

        // Phase one: [counts rows+1 | evidence | empty-part count]
        // contiguous so one read returns the totals and the structural
        // evidence, and phase two's one read the evidence and the count;
        // then the row statuses and the CUB temp.
        uint64_t scan_bytes=0;
        launched(cugeo_geometry_cuda_cpp_fgb_scan_scratch(add(rows,1),&scan_bytes,c->stream),
                 "FlatGeobuf prefix-scan query failed");
        const auto counts_bytes=mul(add(rows,1),sizeof(cugeo_geometry_cuda_cpp_fgb_counts));
        Layout scratch_layout;
        const auto co_off=scratch_layout.slot(add(counts_bytes,sizeof(WithEmptyParts<cugeo_geometry_cuda_cpp_fgb_evidence>))),
            sa_off=scratch_layout.slot(mul(rows,4)),sc_off=scratch_layout.slot(scan_bytes);
        pass.scratch=std::make_unique<Buffer>(c,scratch_layout.bytes); auto& scratch=*pass.scratch;
        auto* counts=at<cugeo_geometry_cuda_cpp_fgb_counts>(scratch,co_off);
        auto* evidence_device=reinterpret_cast<cugeo_geometry_cuda_cpp_fgb_evidence*>(reinterpret_cast<uint8_t*>(counts)+counts_bytes);
        auto* status=at<uint32_t>(scratch,sa_off);
        pass.status=status;
        auto export_status=[&] {
            if (input->row_status)
                launched(cugeo_geometry_cuda_cpp_fgb_export_status(status,rows,null_rows,input->row_status,c->stream,
                             &stats->kernel_launches),
                         "FlatGeobuf row status export launch failed");
        };
        struct { cugeo_geometry_cuda_cpp_fgb_counts totals; cugeo_geometry_cuda_cpp_fgb_evidence evidence; } scanned{};
        static_assert(sizeof(scanned)==sizeof(cugeo_geometry_cuda_cpp_fgb_counts)+sizeof(cugeo_geometry_cuda_cpp_fgb_evidence),
                      "FlatGeobuf evidence block must be contiguous");
        {
            Drain drain{c};
            driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(evidence_device),0,sizeof(cugeo_geometry_cuda_cpp_fgb_evidence),
                                   static_cast<CUstream>(c->stream)));
            launched(cugeo_geometry_cuda_cpp_fgb_scan_rows(&column,counts,status,evidence_device,c->stream,&stats->kernel_launches),
                     "FlatGeobuf structural scan launch failed");
            launched(cugeo_geometry_cuda_cpp_fgb_exclusive_scan(counts,add(rows,1),at<uint8_t>(scratch,sc_off),scan_bytes,c->stream,
                         &stats->primitive_calls),
                     "FlatGeobuf prefix scan failed");
            download(c,&scanned,counts+rows,sizeof(scanned)); synchronize(c);
            if (scanned.evidence.error) { export_status(); synchronize(c); }
        }
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(scanned)); stats->scalar_reads=add(stats->scalar_reads,1);
        if ((pass.error=scanned.evidence.error)) return pass;
        const uint32_t family_mask=scanned.evidence.family_mask;
        uint32_t layout_kind=kind;
        if (layout_kind==CUGEO_GEOMETRY_CUDA_ANY) {
            // Unknown header: the decoded families decide; no present row
            // keeps the Point layout, as for WKB decode. A column mixing
            // Points with regions is laid out as regions, each Point row one
            // part of one single-vertex sequence with family 1.
            const bool regions=(family_mask&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT))!=0;
            layout_kind=regions ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
        }
        auto geometry=std::make_unique<Geometry>(); geometry->kind=layout_kind;
        // Without a present row: the header's family, which every row must
        // hold, else the kind's default as for WKB decode.
        const uint8_t default_family=input->geometry_type ? uint8_t(input->geometry_type) :
            uint8_t(layout_kind==CUGEO_GEOMETRY_CUDA_POINT ? 1 : 3);
        geometry->family_mask=family_mask ? family_mask : 1u<<(default_family-1);
        // The union of row dimensions, NULL rows XY, as for WKB; XY without
        // rows.
        geometry->axes_mask=scanned.evidence.axes_mask ? scanned.evidence.axes_mask : uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
        // Every decoded row has the header's dimension.
        geometry->present_family_mask=family_mask;
        geometry->present_axes_mask=family_mask ? 1u<<input->dimension : 0u;
        geometry->present_point_axes_mask=family_mask&CUGEO_GEOMETRY_CUDA_FAMILY_POINT ? 1u<<input->dimension : 0u;
        geometry->allocation_evidence=c->owned_evidence();
        geometry->rows=rows; geometry->identity=input->identity;

        if (layout_kind==CUGEO_GEOMETRY_CUDA_POINT) {
            Layout layout; const auto co=layout.slot(mul(rows,32)),st=layout.slot(rows),di=layout.slot(rows);
            geometry->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*geometry->buffer;
            {
                Drain drain{c};
                launched(cugeo_geometry_cuda_cpp_fgb_emit_points(&column,at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),
                             c->stream,&stats->kernel_launches),
                         "FlatGeobuf point decode launch failed");
                export_status(); synchronize(c);
            }
            geometry->vertices=rows;
            geometry->points={at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),rows,sx(input->identity)};
            pass.geometry=std::move(geometry);
            return pass;
        }

        const uint64_t parts=scanned.totals.parts,rings=scanned.totals.rings,vertices=scanned.totals.vertices;
        require(parts<=INT64_MAX && rings<=INT64_MAX && vertices<=INT64_MAX,CUGEO_GEOMETRY_CUDA_CAPACITY,
                "FlatGeobuf extent exceeds signed index domain");
        geometry->parts=parts; geometry->rings=rings; geometry->vertices=vertices;
        Layout layout; const auto co=layout.slot(mul(vertices,32)),st=layout.slot(rows),di=layout.slot(rows),fa=layout.slot(rows);
        const auto rp=layout.slot(mul(add(rows,1),8)),pr=layout.slot(mul(add(parts,1),8)),rc=layout.slot(mul(add(rings,1),8));
        geometry->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*geometry->buffer;
        pass.sources=std::make_unique<Buffer>(c,mul(rings,sizeof(cugeo_geometry_cuda_cpp_fgb_source))); auto& sources=*pass.sources;
        WithEmptyParts<cugeo_geometry_cuda_cpp_fgb_evidence> emitted{};
        auto& evidence=emitted.packet;
        {
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_fgb_emit_regions(&column,counts,at<double>(output,co),at<uint8_t>(output,st),
                         at<uint8_t>(output,di),at<uint8_t>(output,fa),at<uint64_t>(output,rp),at<uint64_t>(output,pr),parts,
                         at<uint64_t>(output,rc),rings,vertices,at<cugeo_geometry_cuda_cpp_fgb_source>(sources,0),status,evidence_device,
                         cugeo_geometry_cuda::geometry::null_family(family_mask,default_family),c->stream,&stats->kernel_launches),
                     "FlatGeobuf region decode launch failed");
            count_empty_parts(c,at<uint64_t>(output,pr),parts,empty_parts_after(evidence_device),stats);
            export_status();
            download(c,&emitted,evidence_device,sizeof(emitted));
            synchronize(c);
        }
        geometry->empty_parts=emitted.empty_parts;
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(emitted)); stats->scalar_reads=add(stats->scalar_reads,1);
        if ((pass.error=evidence.error)) return pass;
        geometry->zones={at<double>(output,co),at<uint64_t>(output,rp),at<uint64_t>(output,pr),at<uint64_t>(output,rc),
            at<uint8_t>(output,st),at<uint8_t>(output,fa),at<uint8_t>(output,di),nullptr,nullptr,rows,parts,rings,vertices,
            sx(input->identity)};
        pass.geometry=std::move(geometry);
        return pass;
        };
        // Under the flag a pass whose first failing row is a malformed feature
        // marks every malformed feature it found and decodes again with them
        // read as features without a geometry, so the geometry and its facts
        // are those of the rows without them; the decode then fails where
        // that column fails. Each such pass marks at least its first failing
        // row: a scan failure, then a non-finite ordinate, then none.
        const bool admit=(input->flags&CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED)!=0;
        std::unique_ptr<Buffer> malformed;
        uint64_t rejected=0;
        Pass pass=decode(nullptr);
        while (pass.error) {
            if (!admit || refused(unsigned(~pass.error&0xff))) raise_row_error(pass.error);
            if (!rejected) rejected=pass.error;
            {
                Drain admit_drain{c};
                if (!malformed) {
                    malformed=std::make_unique<Buffer>(c,rows);
                    driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(at<uint8_t>(*malformed,0)),0,rows,
                                           static_cast<CUstream>(c->stream)));
                }
                launched(cugeo_geometry_cuda_cpp_fgb_malformed_rows(pass.status,rows,at<uint8_t>(*malformed,0),c->stream,
                             &stats->kernel_launches),
                         "FlatGeobuf malformed-row mask launch failed");
                admit_drain.retire();
            }
            pass=Pass{};
            pass=decode(at<uint8_t>(*malformed,0));
        }
        if (rejected && d) describe(rejected,d->message,sizeof(d->message));
        stats->retained_bytes=pass.geometry->buffer->bytes;
        stats->scratch_bytes=pin_bytes({pass.scratch.get(),pass.sources.get(),malformed.get()});
        stats->context_owned_device_bytes=
            c->owned-reclaimable_bytes({pass.scratch.get(),pass.sources.get(),malformed.get()});
        stats->observed_peak=driver_memory().residency();
        *out=pass.geometry.release();
    });
}
}
