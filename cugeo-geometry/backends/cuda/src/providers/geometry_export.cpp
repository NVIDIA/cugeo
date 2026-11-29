// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Geometry export: WKB, WKT, native GeoArrow and per-row bbox buffers from the
// normalized layout or complete WKB. One plan pass and one readback size the output;
// the write kernels (io/geometry_export.cu) then fill one provider-owned
// allocation that the returned Result keeps alive. The public envelope wraps
// it in Arrow C structures.
#include "cuda_cpp_internal.hpp"
#include "../io/geoarrow_import.h"
#include "../io/geometry_export.h"
#include <cuda.h>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <limits>

namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_cpp_export_geometry export_geometry_view(const Geometry& g) {
    cugeo_geometry_cuda_cpp_export_geometry v{};
    v.kind=g.kind; v.rows=g.rows; v.empty_parts=g.empty_parts;
    v.source_families=g.source_family_codes();
    v.row_srid=g.row_labels();
    v.srid=g.identity.srid;
    if (g.storage==Geometry::Storage::Wkb) {
        v.wkb=g.wkb->view; v.states=v.wkb.states;
        v.dimensions=v.wkb.dimensions; v.families=v.wkb.families;
        return v;
    }
    if (g.kind==CUGEO_GEOMETRY_CUDA_POINT) {
        v.coordinates=g.points.coordinates; v.states=g.points.states; v.dimensions=g.points.dimensions;
    } else {
        v.coordinates=g.zones.coordinates; v.states=g.zones.states; v.dimensions=g.zones.dimensions;
        v.families=g.zones.families; v.row_parts=g.zones.row_parts; v.part_rings=g.zones.part_rings;
        v.ring_coordinates=g.zones.ring_coordinates;
        require((g.rows==0 || v.families) && v.row_parts && v.part_rings && v.ring_coordinates,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "region geometry lacks per-row family or offset evidence");
    }
    require(g.rows==0 || (v.states && v.dimensions),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"geometry lacks per-row state evidence");
    return v;
}

namespace {
constexpr uint64_t kInt32Max=2147483647u;

// The GeoArrow family of a family set: the one family, or the Multi family
// that holds every family it mixes.
uint32_t geoarrow_family(uint32_t kind,uint32_t m) {
    if (kind==CUGEO_GEOMETRY_CUDA_POINT || m==CUGEO_GEOMETRY_CUDA_FAMILY_POINT) return 1;
    if (m==0 || m==CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON) return 3;
    if (m==CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING) return 2;
    if (m==CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT) return 4;
    if ((m&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING))==0) return 5;
    if ((m&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON))==0) return 6;
    char message[128];
    std::snprintf(message,sizeof(message),"native GeoArrow export needs one family; family mask %#x mixes families",
                  static_cast<unsigned>(m));
    throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED,message);
}
uint32_t geoarrow_dimension(uint32_t m) {
    if (m==0) return CUGEO_GEOMETRY_CUDA_XY;
    require((m&(m-1))==0 && m<=CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "native GeoArrow export needs one dimension; the geometry mixes dimensions");
    uint32_t d=0; while (!(m&(1u<<d))) ++d;
    return d;
}
// The GeoArrow type of the exported range: the families and dimensions of its
// present rows (the plan's type mask, EMPTY rows included). NULL rows
// contribute no type. A range without a present row follows the geometry's
// present masks.
void geoarrow_type(const Geometry& g,uint32_t type_mask,uint32_t& family,uint32_t& dimension) {
    uint32_t families=0,dimensions=0;
    for (uint32_t f=0;f<6;++f)
        for (uint32_t k=0;k<4;++k)
            if (type_mask&(1u<<(f*4+k))) { families|=1u<<f; dimensions|=1u<<k; }
    if (type_mask==0) { families=g.present_family_mask; dimensions=g.present_axes_mask; }
    family=geoarrow_family(g.kind,families); dimension=geoarrow_dimension(dimensions);
}
// The declared GeoArrow type `declared` (ISO WKB type code) of the exported
// range, checked against the (family, dimension) set of its present rows.
void declared_geoarrow_type(const Geometry& g,uint32_t type_mask,uint32_t declared,uint32_t& family,uint32_t& dimension) {
    family=declared%1000; dimension=declared/1000;
    require(family==1 || g.kind!=CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "a declared GeoArrow type other than Point over a Point geometry");
    for (uint32_t f=1;f<=6;++f)
        for (uint32_t k=0;k<4;++k) {
            if (!(type_mask&(1u<<((f-1)*4+k)))) continue;
            const bool member=f==family || (family==5 && f==2) || (family==6 && f==3);
            if (member && k==dimension) continue;
            char message[160];
            std::snprintf(message,sizeof(message),
                          "native GeoArrow export of declared type %u has a row of family %u and dimension %u",
                          static_cast<unsigned>(declared),static_cast<unsigned>(f),static_cast<unsigned>(k));
            throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED,message);
        }
}
unsigned ordinates_of(uint32_t dimension) { return dimension==CUGEO_GEOMETRY_CUDA_XY ? 2 : dimension==CUGEO_GEOMETRY_CUDA_XYZM ? 4 : 3; }

void raise_plan_failure(uint64_t packed_complement) {
    const auto packed=~packed_complement; const auto code=unsigned(packed&0xff);
    if (code==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_INT32_PAYLOAD) throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB payload exceeds Int32 offsets");
    if (code==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_PAYLOAD_BOUND) throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"WKB payload exceeds its allocation");
    char message[160];
    std::snprintf(message,sizeof(message),"geometry export row %llu: %s",static_cast<unsigned long long>(packed>>8),
                  code==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB_COUNT ? "a WKB member, ring or vertex count exceeds UINT32_MAX"
                                                   : "invalid family or dimension code");
    throw Failure(code==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB_COUNT ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_UNSUPPORTED,message);
}

void launch(int status,const char* what) { launched(status,what); }

// The largest WKB payload rows [first, first+count) of g can have: per row a
// root header, a member count and one coordinate (an EMPTY Point's NaN
// ordinates), then per part a header and count (with ringless parts, a
// Point header and NaN ordinates, the larger), per ring a count and per
// vertex a Point header and its ordinates, over the geometry's counts (a
// pending geometry's bounds), which bound the range's. The range's own part,
// ring and vertex counts are known only on the device, so a strict sub-range
// reserves for the whole geometry; reading them would wait.
uint64_t wkb_bound(const Geometry& g,const cugeo_geometry_cuda_cpp_export_geometry& geometry,uint64_t count,
                   const cugeo_geometry_cuda_cpp_export_wkb& wkb) {
    const uint32_t axes=g.axes_mask;
    const uint64_t ordinates=axes&(1u<<CUGEO_GEOMETRY_CUDA_XYZM) || !axes ? 4 : axes&((1u<<CUGEO_GEOMETRY_CUDA_XYZ)|(1u<<CUGEO_GEOMETRY_CUDA_XYM)) ? 3 : 2;
    const uint64_t cb=8*ordinates,header=5+(wkb.ewkb && (wkb.srid || wkb.effective_srids) ? 4 : 0),part=g.empty_parts ? 5+cb : 9;
    if (geometry.kind==CUGEO_GEOMETRY_CUDA_POINT) return mul(count,header+cb);
    return add(add(mul(count,header+4+cb),mul(g.parts,part)),add(mul(g.rings,4),mul(g.vertices,5+cb)));
}

// The stream-ordered WKB export (geometry_export.h): the plan and scan, then
// the write. The caller's outcome words and the word that stops the writes are
// published by the row pass for Point and normalized views, and by
// publish_program after preparation for other stored WKB. The row writer uses
// wkb_bound; the stored program uses its source bytes. The result keeps its
// scratch; its Completion makes its release wait for the work.
void export_ordered(Context* c,const Geometry& g,const cugeo_geometry_cuda_cuda_geometry_export_desc* input,
                    const cugeo_geometry_cuda_cpp_export_geometry& geometry,const cugeo_geometry_cuda_cpp_export_wkb& wkb,bool stored,void** out,
                    cugeo_geometry_cuda_provider_geometry_export* view,cugeo_geometry_cuda_geometry_export_info* info,cugeo_geometry_cuda_stats* stats,
                    bool sample_residency) {
    const uint64_t first=input->first_row,count=input->row_count;
    const uint32_t width=wkb.offset_width;
    stats->runtime_baseline=sample_residency ? driver_memory().residency() : 0;
    AllocationPlan allocation(c,stats);
    auto* stream=static_cast<CUstream>(c->stream);
    {
        Event entry; driver(cuEventRecord(entry.value,input->stream));
        driver(cuStreamWaitEvent(stream,entry.value,0));
    }
    uint64_t source_bytes=stored ? g.wkb->view.payload_bytes : 0;
    if (stored && g.wkb->view.ends) {
        if (g.mapped_row_bytes) source_bytes=mul(g.mapped_row_bytes,count);
        else {
            Drain drain{c};
            download(c,&source_bytes,&g.publication->logical_bytes,sizeof(source_bytes));
            drain.retire();
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(source_bytes));
            stats->scalar_reads=add(stats->scalar_reads,1);
        }
    }
    const uint64_t capacity=stored ? add(source_bytes,mul(count,4)) : wkb_bound(g,geometry,count,wkb);
    require(capacity<(uint64_t(1)<<62),CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB payload exceeds the 2^62-byte export domain");
    uint64_t scan_bytes=0;
    const uint64_t items=stored ? source_bytes/4 : 0;
    if (stored) launch(cugeo_geometry_cuda_cpp_wkb_prepare_scratch(count,items,&scan_bytes,c->stream),"WKB program scan query failed");
    else launch(cugeo_geometry_cuda_cpp_export_scan_scratch(add(count,1),&scan_bytes,c->stream),"export prefix-scan query failed");
    const uint64_t sizes_bytes=mul(add(count,1),8);
    Layout scratch_layout;
    const auto sizes_offset=scratch_layout.slot(add(sizes_bytes,sizeof(cugeo_geometry_cuda_cpp_export_plan)));
    const auto scan_offset=scratch_layout.slot(scan_bytes),failure_offset=scratch_layout.slot(8);
    const auto ring_bytes_offset=g.kind!=CUGEO_GEOMETRY_CUDA_POINT ? scratch_layout.slot(mul(g.rings,8)) : 0;
    const auto pair_offset=scratch_layout.slot(stored ? mul(add(count,1),sizeof(cugeo_geometry_cuda_cpp_wkb_pair)) : 0);
    const auto item_offset=scratch_layout.slot(mul(items,sizeof(cugeo_geometry_cuda_cpp_wkb_item)));
    const auto words_offset=scratch_layout.slot(stored ? mul(add(items,1),8) : 0);
    const auto endian_offset=scratch_layout.slot(stored ? mul(add(items,1),8) : 0);
    const auto evidence_offset=scratch_layout.slot(stored ? sizeof(cugeo_geometry_cuda_cpp_wkb_evidence) : 0);
    const auto carry_offset=scratch_layout.slot(stored ? 3*sizeof(cugeo_geometry_cuda_cpp_wkb_pair) : 0);
    Layout layout; const auto validity_offset=layout.slot(cugeo_geometry_cuda_cpp_export_validity_bytes(count));
    const auto offsets_offset=layout.slot(mul(add(count,1),width)),payload_offset=layout.slot(capacity);
    auto result=std::make_unique<Result>(c);
    result->scratch=std::make_unique<Buffer>(c,scratch_layout.bytes); auto& scratch=*result->scratch;
    result->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*result->buffer;
    auto* sizes=at<uint64_t>(scratch,sizes_offset);
    auto* plan=reinterpret_cast<cugeo_geometry_cuda_cpp_export_plan*>(reinterpret_cast<uint8_t*>(sizes)+sizes_bytes);
    auto* failure=at<uint64_t>(scratch,failure_offset);
    auto* bitmap=at<uint32_t>(output,validity_offset);
    Drain drain{c};
    if (stored) {
        const cugeo_geometry_cuda_cpp_wkb_program program{at<cugeo_geometry_cuda_cpp_wkb_pair>(scratch,pair_offset),
            at<cugeo_geometry_cuda_cpp_wkb_item>(scratch,item_offset),at<uint64_t>(scratch,words_offset),
            at<uint64_t>(scratch,endian_offset),at<cugeo_geometry_cuda_cpp_wkb_evidence>(scratch,evidence_offset),
            at<cugeo_geometry_cuda_cpp_wkb_pair>(scratch,carry_offset),at<uint8_t>(scratch,scan_offset),scan_bytes,items};
        launch(cugeo_geometry_cuda_cpp_wkb_prepare(geometry.wkb,first,count,g.identity.srid,wkb,program,c->stream,
                                     &stats->kernel_launches,&stats->primitive_calls),"WKB export preparation failed");
        if (count) launch(cugeo_geometry_cuda_cpp_export_validity(&geometry,first,count,0u,bitmap,c->stream,&stats->kernel_launches),
                          "export validity launch failed");
        launch(cugeo_geometry_cuda_cpp_wkb_execute_ordered(geometry.wkb,count,program,capacity,
                   at<int64_t>(output,offsets_offset),at<uint8_t>(output,payload_offset),wkb.big_endian,
                   input->outcome,c->stream,&stats->kernel_launches),"WKB export publication failed");
    } else {
    driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(plan),0,sizeof(cugeo_geometry_cuda_cpp_export_plan),stream));
    launch(cugeo_geometry_cuda_cpp_export_plan_rows(&geometry,first,count,CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB,&wkb,nullptr,sizes,nullptr,plan,
                                      c->stream,&stats->kernel_launches),"export plan launch failed");
    launch(cugeo_geometry_cuda_cpp_export_scan(sizes,add(count,1),at<uint8_t>(scratch,scan_offset),scan_bytes,c->stream,
                                 &stats->primitive_calls),"export prefix scan failed");
    const cugeo_geometry_cuda_cpp_export_publication publication{capacity,g.import_failure,failure,input->outcome};
    if (count) launch(cugeo_geometry_cuda_cpp_export_validity(&geometry,first,count,0u,bitmap,c->stream,&stats->kernel_launches),
                      "export validity launch failed");
    launch(cugeo_geometry_cuda_cpp_export_wkb_write(&geometry,first,count,&wkb,plan,g.kind==CUGEO_GEOMETRY_CUDA_POINT ? 0 : g.vertices,sizes,
                                      at<uint8_t>(output,offsets_offset),at<uint8_t>(output,payload_offset),
                                      at<uint64_t>(scratch,ring_bytes_offset),&publication,c->stream,
                                      &stats->kernel_launches),
           "WKB export launch failed");
    }
    result->completion.record(c);
    driver(cuStreamWaitEvent(input->stream,result->completion.value,0));
    drain.deferred();
    cugeo_geometry_cuda_provider_geometry_export v{};
    v.encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB; v.rows=count; v.null_count=UINT64_MAX; v.offset_width=width;
    v.validity=reinterpret_cast<const uint8_t*>(bitmap); v.offsets[0]=at<uint8_t>(output,offsets_offset);
    v.payload=at<uint8_t>(output,payload_offset); v.payload_bytes=capacity; v.ready=result->completion.value;
    if (info) {
        const double nan=std::numeric_limits<double>::quiet_NaN();
        info->type_mask=0; info->reserved0=0; info->rows=count; info->null_count=0; info->empty_count=0;
        info->payload_bytes=0; info->bounds[0]=info->bounds[1]=info->bounds[2]=info->bounds[3]=nan;
        info->allocation_bytes=output.page ? output.extent : output.bytes; info->allocation_base=output.address;
    }
    stats->retained_bytes=add(output.bytes,scratch.bytes);
    stats->context_owned_device_bytes=c->owned;
    stats->observed_peak=sample_residency ? driver_memory().residency() : 0;
    *view=v; *out=result.release();
}
}

WkbImagePlan plan_wkb_image(Context* c,const Geometry& g,cugeo_geometry_cuda_stats* stats,bool preserve_members) {
    require(g.storage!=Geometry::Storage::Wkb,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"WKB image of a non-normalized geometry");
    const uint64_t count=g.rows;
    require(count<(uint64_t(1)<<56),CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB image row count exceeds the 2^56-row domain");
    const auto geometry=export_geometry_view(g);
    const cugeo_geometry_cuda_cpp_export_wkb wkb{preserve_members ? 1u : 0u,0,8,0};
    uint64_t scan_bytes=0;
    launch(cugeo_geometry_cuda_cpp_export_scan_scratch(add(count,1),&scan_bytes,c->stream),"WKB image prefix-scan query failed");
    const uint64_t sizes_bytes=mul(add(count,1),8);
    // The payload total (sizes[count]), the plan and a copy of the claim
    // total sit together, so one read returns all three.
    using Evidence = WkbImageEvidence;
    static_assert(sizeof(Evidence)==sizeof(cugeo_geometry_cuda_cpp_export_plan)+16);
    Layout scratch_layout;
    const auto sizes_offset=scratch_layout.slot(add(sizes_bytes,sizeof(Evidence)-8));
    const auto claim_counts_offset=scratch_layout.slot(sizes_bytes);
    const auto scan_offset=scratch_layout.slot(scan_bytes);
    WkbImagePlan result;
    auto& image=result.image;
    image.completion=std::make_unique<Completion>();
    Drain pending{c};
    image.scratch=std::make_unique<Buffer>(c,scratch_layout.bytes);
    auto& scratch=*image.scratch;
    auto* sizes=at<uint64_t>(scratch,sizes_offset);
    auto* evidence_device=reinterpret_cast<Evidence*>(sizes+count);
    auto* plan_device=&evidence_device->plan;
    auto* claim_counts=at<uint64_t>(scratch,claim_counts_offset);
    {
        Drain drain{c};
        driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(plan_device),0,sizeof(cugeo_geometry_cuda_cpp_export_plan),
                               static_cast<CUstream>(c->stream)));
        launch(cugeo_geometry_cuda_cpp_export_plan_rows(&geometry,0,count,CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB,&wkb,nullptr,sizes,nullptr,plan_device,c->stream,
                                          &stats->kernel_launches),"WKB image plan launch failed");
        launch(cugeo_geometry_cuda_cpp_export_scan(sizes,add(count,1),at<uint8_t>(scratch,scan_offset),scan_bytes,c->stream,
                                     &stats->primitive_calls),"WKB image prefix scan failed");
        launch(cugeo_geometry_cuda_cpp_export_nan_points(&geometry,0,count,&wkb,nullptr,claim_counts,nullptr,c->stream,
                                           &stats->kernel_launches),"WKB image NaN Point count launch failed");
        launch(cugeo_geometry_cuda_cpp_export_scan(claim_counts,add(count,1),at<uint8_t>(scratch,scan_offset),scan_bytes,
                                     c->stream,&stats->primitive_calls),"WKB image NaN Point scan failed");
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(&evidence_device->claims),
                                 reinterpret_cast<CUdeviceptr>(claim_counts+count),8,static_cast<CUstream>(c->stream)));
        image.completion->record(c);
        drain.deferred();
    }
    result.evidence=evidence_device; result.sizes=sizes; result.claim_counts=claim_counts;
    result.encoding=wkb;
    pending.deferred();
    return result;
}

WkbImage write_wkb_image(Context* c,const Geometry& g,cugeo_geometry_cuda_stats* stats,WkbImagePlan&& prepared,
    uint64_t payload_bytes,uint64_t claims,uint64_t failure,uint64_t rings,uint64_t vertices,bool ordered) {
    if (failure) raise_plan_failure(failure);
    require(payload_bytes<(uint64_t(1)<<62),CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB image exceeds the 2^62-byte export domain");
    const auto count=g.rows, sizes_bytes=mul(add(count,1),8);
    const auto geometry=export_geometry_view(g);
    const auto wkb=prepared.encoding;
    auto* sizes=prepared.sizes;
    auto* claim_counts=prepared.claim_counts;
    auto* plan_device=&prepared.evidence->plan;
    auto image=std::move(prepared.image);
    Drain pending{c};
    Layout layout;
    const auto offsets=layout.slot(sizes_bytes),payload=layout.slot(payload_bytes),
               nan_points=layout.slot(mul(claims,8));
    image.buffer=std::make_unique<Buffer>(c,layout.bytes);
    image.ring_bytes=std::make_unique<Buffer>(c,g.kind==CUGEO_GEOMETRY_CUDA_POINT ? 0 : mul(rings,8));
    auto& ring_bytes=*image.ring_bytes;
    {
        Drain drain{c};
        launch(cugeo_geometry_cuda_cpp_export_wkb_write(&geometry,0,count,&wkb,plan_device,vertices,sizes,
                                          at<uint8_t>(*image.buffer,offsets),at<uint8_t>(*image.buffer,payload),
                                          g.kind==CUGEO_GEOMETRY_CUDA_POINT ? nullptr : at<uint64_t>(ring_bytes,0),nullptr,c->stream,
                                          &stats->kernel_launches),"WKB image write launch failed");
        if (claims)
            launch(cugeo_geometry_cuda_cpp_export_nan_points(&geometry,0,count,&wkb,sizes,claim_counts,
                                               at<uint64_t>(*image.buffer,nan_points),c->stream,
                                               &stats->kernel_launches),"WKB image NaN Point write launch failed");
        if (ordered) drain.deferred(); else drain.retire();
    }
    auto& v=image.view;
    v.rows=count;
    v.offsets=at<int64_t>(*image.buffer,offsets);v.offsets_bytes=sizes_bytes;
    v.payload=at<uint8_t>(*image.buffer,payload);v.payload_bytes=payload_bytes;
    v.states=geometry.states;v.states_bytes=count;
    v.nan_points=claims ? at<uint64_t>(*image.buffer,nan_points) : nullptr;v.nan_points_bytes=mul(claims,8);
    if (ordered) {
        v.payload_size=sizes+count; v.nan_points_count=claim_counts+count; v.failure=g.import_failure;
        image.completion->record(c);pending.deferred();
    } else pending.settled();
    return image;
}

WkbImage wkb_image(Context* c,const Geometry& g,cugeo_geometry_cuda_stats* stats,bool ordered,bool preserve_members) {
    require(ordered || !g.import_failure,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"WKB image of a non-normalized geometry");
    auto prepared=plan_wkb_image(c,g,stats,preserve_members);
    WkbImageEvidence evidence{};
    if (!ordered) {
        Drain drain{c};
        download(c,&evidence,prepared.evidence,sizeof(evidence)); drain.retire();
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(evidence));
        stats->scalar_reads=add(stats->scalar_reads,1);
    }
    const auto payload=ordered ? wkb_bound(g,export_geometry_view(g),g.rows,prepared.encoding) : evidence.total;
    return write_wkb_image(c,g,stats,std::move(prepared),payload,
        ordered ? add(g.rows,g.vertices) : evidence.claims,evidence.plan.failure,
        ordered ? g.rings : evidence.plan.rings_end-evidence.plan.rings_begin,
        ordered ? g.vertices : evidence.plan.vertices_end-evidence.plan.vertices_begin,ordered);
}

cugeo_geometry_cuda_status stream_failure_status(uint64_t failure_word,cugeo_geometry_cuda_diagnostic* d) noexcept {
    const auto failure=failure_word;
    return guarded(d,[&] {
        if (!failure) return;
        const auto code=unsigned(~failure&0xff);
        if (code==CUGEO_GEOMETRY_CUDA_CPP_STREAM_EXTRACT_RANGE) {
            char message[160];
            std::snprintf(message,sizeof(message),"collection extract of row %llu: a row id is outside the input",
                          static_cast<unsigned long long>((~failure)>>8));
            throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,message);
        }
        if (code==CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_CAPACITY) throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY,"collection extract exceeds Int64 payload");
        if (code==CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL) throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"collection extract structural validation failed");
        if ((code>=CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_ROW_BASE && code<=CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_ROW_BASE+CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX) || (code>CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_FAMILY_BASE && code<=CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_FAMILY_BASE+7)) {
            cugeo_geometry_cuda_cpp_wkb_failures rejected{};rejected.failed_rows=1;rejected.first_row=(~failure_word)>>8;
            rejected.first_status=code>CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_FAMILY_BASE ? CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED : code-CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_ROW_BASE;
            rejected.first_family=code>CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_FAMILY_BASE ? code-CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_FAMILY_BASE : code==CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_ROW_BASE+CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION ? 7 : 0;
            wkb::reject(rejected);
        }
        if (code<=CUGEO_GEOMETRY_CUDA_CPP_GEOARROW_EMPTY_POINT) raise_geoarrow_failure(failure);
        require(code>CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAILURE_BASE && code<=CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAILURE_BASE+CUGEO_GEOMETRY_CUDA_CPP_EXPORT_PAYLOAD_BOUND,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"no stream-ordered call writes this failure word");
        raise_plan_failure(~(~failure-CUGEO_GEOMETRY_CUDA_CPP_EXPORT_FAILURE_BASE));
    });
}

cugeo_geometry_cuda_status geometry_export_arrow(void* context,void* resource,const cugeo_geometry_cuda_cuda_geometry_export_desc* input,void** out,
                                   cugeo_geometry_cuda_provider_geometry_export* view,cugeo_geometry_cuda_geometry_export_info* info,
                                   cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        cugeo_geometry_cuda_stats local=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        const bool sample_residency=stats!=nullptr;
        if (!stats) stats=&local;
        auto* c=static_cast<Context*>(context); Scope scope(c);
        const auto& g=*static_cast<Geometry*>(resource);
        const uint32_t encoding=input->encoding;
        const uint64_t first=input->first_row,count=input->row_count;
        require(first<=g.rows && count<=g.rows-first,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"export row range exceeds the geometry");
        require(count<(uint64_t(1)<<56),CUGEO_GEOMETRY_CUDA_CAPACITY,"export row count exceeds the 2^56-row domain");
        require(input->effective_srids_bytes==(input->effective_srids ? mul(count,4) : 0),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"effective SRID span/extent mismatch");
        require(!input->effective_srids || reinterpret_cast<uintptr_t>(input->effective_srids)%4==0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned effective SRID span");
        device_span(c,input->effective_srids,input->effective_srids_bytes);
        const bool wkb_storage=g.storage==Geometry::Storage::Wkb;
        require(!wkb_storage || encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT ||
                (encoding == CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB &&
                                 !(input->flags & ~uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB | CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN))),
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported encoding or flags for WKB storage");
        // Certified Point records are written by the Point row writer from
        // their stored ordinates; other WKB runs the certified byte program.
        const bool point_records=wkb_storage && encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB && !(g.wkb->summary.families()&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT));
        const bool private_wkb=wkb_storage && !point_records && encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
        auto geometry=export_geometry_view(g);
        if (point_records) geometry.kind=CUGEO_GEOMETRY_CUDA_POINT;
        const uint32_t width=(input->flags&CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS) ? 4 : 8;
        cugeo_geometry_cuda_cpp_export_wkb wkb{};
        wkb.ewkb=(input->flags&CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB) ? 1u : 0u; wkb.srid=g.identity.srid; wkb.offset_width=width;
        wkb.big_endian=(input->flags&CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN) ? 1u : 0u;
        wkb.effective_srids=input->effective_srids ? input->effective_srids
            : !private_wkb && g.row_labels() ? g.row_labels()+first : nullptr;
        if (input->stream) {
            require(encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"a stream-ordered geometry export writes WKB only");
            stream_owner(c,input->stream);
            require(input->outcome && reinterpret_cast<uintptr_t>(input->outcome)%8==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "a stream-ordered geometry export needs 8-byte aligned outcome words");
            device_span(c,input->outcome,8*CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS);
            export_ordered(c,g,input,geometry,wkb,private_wkb,out,view,info,stats,sample_residency);
            return;
        }
        require(!input->outcome,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"geometry export outcome words need a stream");
        require(!g.import_failure,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"a pending geometry exports only stream-ordered");
        const auto cpp_encoding=encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB ? CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB
            : encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW ? CUGEO_GEOMETRY_CUDA_CPP_EXPORT_GEOARROW
            : encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY ? CUGEO_GEOMETRY_CUDA_CPP_EXPORT_ORDER_KEY
            : encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT ? CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKT : CUGEO_GEOMETRY_CUDA_CPP_EXPORT_BBOX;
        // WKB, ORDER_KEY and WKT are all sized rows with a scanned payload.
        const bool order_key=cpp_encoding==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_ORDER_KEY;
        const bool is_text=cpp_encoding==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKT;
        const bool is_wkb=cpp_encoding==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_WKB || order_key || is_text;
        cugeo_geometry_cuda_cpp_export_wkt wkt{};
        wkt.extended=(input->flags&CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT) ? 1u : 0u; wkt.srid=g.identity.srid;
        // Digits past the shortest representation's at most 17 change nothing.
        wkt.places=input->decimal_digits<64 ? input->decimal_digits : 64u; wkt.offset_width=width;
        // The WKT vertex text spans every vertex the range can hold: the
        // range's own vertices are known only on the device.
        const uint64_t vertex_bound=g.kind==CUGEO_GEOMETRY_CUDA_POINT ? count : g.vertices;

        stats->runtime_baseline=sample_residency ? driver_memory().residency() : 0;
        AllocationPlan allocation(c,stats);
        auto* stream=static_cast<CUstream>(c->stream);

        Layout scratch_layout; uint64_t sizes_offset=0,plan_offset=0,scan_offset=0,scan_bytes=0;
        uint64_t items_offset=0,words_offset=0,endian_offset=0,carry_offset=0,capacity=0;
        uint64_t vertex_text_offset=0,ring_dimensions_offset=0;
        cugeo_geometry_cuda_cpp_export_wkt_records records{};
        uint64_t row_fields_offset=0,row_spans_offset=0,span_vertices_offset=0,span_positions_offset=0;
        uint64_t frames_offset=0,spans_offset=0;
        const uint64_t sizes_bytes=is_wkb ? mul(add(count,1),8) : 0;
        if (private_wkb) {
            const auto& summary=g.wkb->summary;
            const auto source=reinterpret_cast<uintptr_t>(geometry.wkb.payload);
            const auto base=reinterpret_cast<uintptr_t>(g.buffer->address);
            require(g.buffer->owner==c && (!geometry.wkb.payload_bytes ||
                    (source>=base && source-base<=g.buffer->logical_bytes &&
                     geometry.wkb.payload_bytes<=g.buffer->logical_bytes-(source-base) &&
                     geometry.wkb.payload_bytes<=UINTPTR_MAX-source)),
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"private export source base extent differs");
            require(summary.fields<=geometry.wkb.payload_bytes/4 && summary.max_fields<=summary.fields &&
                    bool(summary.fields)==bool(summary.max_fields),CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"private WKB inventory bound differs");
            capacity=!summary.max_fields ? 0 : count>summary.fields/summary.max_fields ? summary.fields : count*summary.max_fields;
            launch(cugeo_geometry_cuda_cpp_wkb_prepare_scratch(count,capacity,&scan_bytes,c->stream),"private export scan query failed");
            sizes_offset=scratch_layout.slot(mul(add(count,1),sizeof(cugeo_geometry_cuda_cpp_wkb_pair)));
            items_offset=scratch_layout.slot(mul(capacity,sizeof(cugeo_geometry_cuda_cpp_wkb_item)));
            words_offset=scratch_layout.slot(mul(add(capacity,1),8));
            endian_offset=scratch_layout.slot(mul(add(capacity,1),8));
            plan_offset=scratch_layout.slot(sizeof(cugeo_geometry_cuda_cpp_wkb_evidence));
            carry_offset=scratch_layout.slot(3*sizeof(cugeo_geometry_cuda_cpp_wkb_pair));scan_offset=scratch_layout.slot(scan_bytes);
        } else if (is_wkb) {
            launch(cugeo_geometry_cuda_cpp_export_scan_scratch(add(count,1),&scan_bytes,c->stream),"export prefix-scan query failed");
            if (is_text) {
                uint64_t vertex_scan_bytes=0;
                launch(cugeo_geometry_cuda_cpp_export_scan_scratch(add(vertex_bound,1),&vertex_scan_bytes,c->stream),
                       "export prefix-scan query failed");
                scan_bytes=std::max(scan_bytes,vertex_scan_bytes);
                vertex_text_offset=scratch_layout.slot(mul(add(vertex_bound,1),8));
                if (wkb_storage) {
                    records.capacity=g.wkb->summary.fields;
                    uint64_t record_scan_bytes=0;
                    launch(cugeo_geometry_cuda_cpp_export_scan_scratch(add(records.capacity,1),&record_scan_bytes,c->stream),
                           "WKT record prefix-scan query failed");
                    scan_bytes=std::max(scan_bytes,record_scan_bytes);
                    row_fields_offset=scratch_layout.slot(mul(add(count,1),8));
                    row_spans_offset=scratch_layout.slot(mul(add(count,1),8));
                    span_vertices_offset=scratch_layout.slot(mul(add(records.capacity,1),8));
                    span_positions_offset=scratch_layout.slot(mul(records.capacity,8));
                    frames_offset=scratch_layout.slot(mul(records.capacity,sizeof(cugeo_geometry_cuda_cpp_export_wkt_frame)));
                    spans_offset=scratch_layout.slot(mul(records.capacity,sizeof(cugeo_geometry_cuda_cpp_export_wkt_span)));
                } else if (g.kind!=CUGEO_GEOMETRY_CUDA_POINT) ring_dimensions_offset=scratch_layout.slot(g.rings);
            }
            sizes_offset=scratch_layout.slot(add(sizes_bytes,sizeof(cugeo_geometry_cuda_cpp_export_plan)));
            plan_offset=sizes_offset+sizes_bytes; scan_offset=scratch_layout.slot(scan_bytes);
        } else plan_offset=scratch_layout.slot(sizeof(cugeo_geometry_cuda_cpp_export_plan));
        Buffer scratch(c,scratch_layout.bytes);
        require(!private_wkb || scratch.logical_bytes<=UINTPTR_MAX-reinterpret_cast<uintptr_t>(scratch.address),
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"private export scratch base extent differs");
        auto* sizes=is_wkb && !private_wkb ? at<uint64_t>(scratch,sizes_offset) : nullptr;
        auto* plan_device=at<cugeo_geometry_cuda_cpp_export_plan>(scratch,plan_offset);
        if (is_text && wkb_storage) {
            records.row_fields=at<uint64_t>(scratch,row_fields_offset);
            records.row_spans=at<uint64_t>(scratch,row_spans_offset);
            records.vertices=at<uint64_t>(scratch,span_vertices_offset);
            records.positions=at<uint64_t>(scratch,span_positions_offset);
            records.frames=at<cugeo_geometry_cuda_cpp_export_wkt_frame>(scratch,frames_offset);
            records.spans=at<cugeo_geometry_cuda_cpp_export_wkt_span>(scratch,spans_offset);
        }
        struct { uint64_t total; cugeo_geometry_cuda_cpp_export_plan plan; } evidence{};
        static_assert(sizeof(evidence)==8+sizeof(cugeo_geometry_cuda_cpp_export_plan),"export evidence block must be contiguous");
        cugeo_geometry_cuda_cpp_wkb_evidence certified{};
        const cugeo_geometry_cuda_cpp_wkb_program program{at<cugeo_geometry_cuda_cpp_wkb_pair>(scratch,sizes_offset),
            at<cugeo_geometry_cuda_cpp_wkb_item>(scratch,items_offset),at<uint64_t>(scratch,words_offset),
            at<uint64_t>(scratch,endian_offset),at<cugeo_geometry_cuda_cpp_wkb_evidence>(scratch,plan_offset),
            at<cugeo_geometry_cuda_cpp_wkb_pair>(scratch,carry_offset),at<uint8_t>(scratch,scan_offset),scan_bytes,capacity};
        {
            Drain drain{c};
            if (private_wkb) {
                launch(cugeo_geometry_cuda_cpp_wkb_prepare(geometry.wkb,first,count,g.identity.srid,wkb,program,c->stream,
                    &stats->kernel_launches,&stats->primitive_calls),"private export preparation failed");
                download(c,&certified,program.evidence,sizeof(certified));
            } else {
                driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(plan_device),0,sizeof(cugeo_geometry_cuda_cpp_export_plan),stream));
                auto* ring_dimensions=is_text && !wkb_storage && g.kind!=CUGEO_GEOMETRY_CUDA_POINT ? at<uint8_t>(scratch,ring_dimensions_offset) : nullptr;
                if (!(is_text && wkb_storage)) launch(cugeo_geometry_cuda_cpp_export_plan_rows(&geometry,first,count,cpp_encoding,&wkb,is_text ? &wkt : nullptr,sizes,
                    ring_dimensions,plan_device,c->stream,&stats->kernel_launches),"export plan launch failed");
                if (is_text)
                    launch(cugeo_geometry_cuda_cpp_export_wkt_size(&geometry,first,count,&wkt,plan_device,vertex_bound,ring_dimensions,
                        at<uint64_t>(scratch,vertex_text_offset),sizes,wkb_storage ? &records : nullptr,
                        at<uint8_t>(scratch,scan_offset),scan_bytes,
                        c->stream,&stats->kernel_launches,&stats->primitive_calls),"WKT size launch failed");
                if (is_wkb) {
                    launch(cugeo_geometry_cuda_cpp_export_scan(sizes,add(count,1),at<uint8_t>(scratch,scan_offset),scan_bytes,c->stream,
                        &stats->primitive_calls),"export prefix scan failed");
                    download(c,&evidence,sizes+count,sizeof(evidence));
                } else download(c,&evidence.plan,plan_device,sizeof(evidence.plan));
            }
            drain.retire();
        }
        if (private_wkb) {
            if (certified.plan.failure) {
                if (((~certified.plan.failure)&255)==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_CAPACITY)
                    throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY,"private WKB exceeds the 2^62-byte export domain");
                const auto relative=(~certified.plan.failure)>>8;
                require(relative<count && relative<=UINT64_MAX-first,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"private export diagnostic row differs");
                char message[128];std::snprintf(message,sizeof(message),"private export row %llu failed certification",
                    static_cast<unsigned long long>(first+relative));
                throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,message);
            }
            require(certified.completed==31 && certified.bytes<(uint64_t(1)<<62) && certified.items<=capacity &&
                    certified.endian<=certified.words && certified.words<=certified.bytes/8 &&
                    certified.plan.null_count<=count && certified.plan.empty_count<=count-certified.plan.null_count &&
                    bool(certified.plan.type_mask)==(certified.plan.null_count<count) &&
                    bool(certified.items)==(certified.plan.null_count<count) &&
                    certified.items>=count-certified.plan.null_count &&
                    certified.bytes>=5*(count-certified.plan.null_count) &&
                    !(certified.plan.type_mask&0xf0000000u) && !certified.plan.reserved &&
                    !certified.plan.parts_begin && !certified.plan.parts_end && !certified.plan.rings_begin &&
                    !certified.plan.rings_end && !certified.plan.vertices_begin && !certified.plan.vertices_end,
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"private export proof packet differs");
            evidence.total=certified.bytes;evidence.plan=certified.plan;
        }
        stats->d2h_bytes=add(stats->d2h_bytes,private_wkb ? sizeof(certified) : is_wkb ? sizeof(evidence) : sizeof(evidence.plan));
        stats->scalar_reads=add(stats->scalar_reads,1);
        const auto& plan=evidence.plan;
        if (plan.failure) raise_plan_failure(plan.failure);
        uint32_t family=0,dimension=0;
        if (encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW) {
            if (input->geometry_type) declared_geoarrow_type(g,plan.type_mask,input->geometry_type,family,dimension);
            else geoarrow_type(g,plan.type_mask,family,dimension);
        }
        const uint64_t payload_bytes=is_wkb ? evidence.total : 0;
        require(payload_bytes<(uint64_t(1)<<62),CUGEO_GEOMETRY_CUDA_CAPACITY,
                is_text ? "WKT payload exceeds the 2^62-byte export domain"
                        : "WKB payload exceeds the 2^62-byte export domain");
        require(width==8 || payload_bytes<=CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_PAYLOAD_LIMIT,CUGEO_GEOMETRY_CUDA_CAPACITY,
                is_text ? "WKT payload exceeds Int32 offsets" : "WKB payload exceeds Int32 offsets");

        // Phase two: the output allocation and write scratch.
        const bool bbox=cpp_encoding==CUGEO_GEOMETRY_CUDA_CPP_EXPORT_BBOX;
        const uint64_t null_count=bbox ? add(plan.null_count,plan.empty_count) : plan.null_count;
        auto result=std::make_unique<Result>(c);
        cugeo_geometry_cuda_provider_geometry_export v{};
        v.encoding=encoding; v.rows=count; v.null_count=null_count; v.offset_width=width;
        Layout layout; const auto validity_offset=layout.slot(cugeo_geometry_cuda_cpp_export_validity_bytes(count));
        uint64_t offset_slots[3]{},ordinate_slots[4]{},payload_offset=0;
        const uint64_t parts=plan.parts_end-plan.parts_begin,rings=plan.rings_end-plan.rings_begin,
            vertices=plan.vertices_end-plan.vertices_begin;
        // GeoArrow list levels: the index chain each level applies, where it
        // starts, how many elements it has and the base its child subtracts.
        struct Level { const uint64_t* chain[3]; uint32_t length; uint64_t start,n,base; } levels[3]{};
        // A MultiPoint with EMPTY members writes one coordinate per part, NaN
        // for a ringless one, since GeoArrow MultiPoint has no part level.
        const bool part_points=family==4 && g.empty_parts!=0;
        if (is_wkb) {
            offset_slots[0]=layout.slot(mul(add(count,1),width)); payload_offset=layout.slot(payload_bytes);
        } else if (!bbox) {
            v.family=family; v.dimension=dimension; v.ordinate_count=ordinates_of(dimension);
            const auto* rp=geometry.row_parts; const auto* pr=geometry.part_rings; const auto* rc=geometry.ring_coordinates;
            switch (family) {
            case 1: v.depth=0; break;
            case 2: case 4: v.depth=1;
                levels[0]=part_points ? Level{{rp},1,first,count,plan.parts_begin}
                                      : Level{{rp,pr,rc},3,first,count,plan.vertices_begin};
                break;
            case 3: v.depth=2; levels[0]={{rp,pr},2,first,count,plan.rings_begin};
                levels[1]={{rc},1,plan.rings_begin,rings,plan.vertices_begin}; break;
            case 5: v.depth=2; levels[0]={{rp},1,first,count,plan.parts_begin};
                levels[1]={{pr,rc},2,plan.parts_begin,parts,plan.vertices_begin}; break;
            default: v.depth=3; levels[0]={{rp},1,first,count,plan.parts_begin};
                levels[1]={{pr},1,plan.parts_begin,parts,plan.rings_begin};
                levels[2]={{rc},1,plan.rings_begin,rings,plan.vertices_begin}; break;
            }
            v.coordinates=family==1 ? count : part_points ? parts : vertices;
            for (uint32_t k=0;k<v.depth;++k) {
                // Offsets index the next level (or the coordinates).
                const uint64_t child=k+1<v.depth ? levels[k+1].n : v.coordinates;
                require(width==8 || child<=kInt32Max,CUGEO_GEOMETRY_CUDA_CAPACITY,"GeoArrow offsets exceed Int32");
                offset_slots[k]=layout.slot(mul(add(levels[k].n,1),width)); v.lengths[k]=levels[k].n;
            }
            for (uint32_t k=0;k<v.ordinate_count;++k) ordinate_slots[k]=layout.slot(mul(v.coordinates,8));
        } else {
            for (uint32_t k=0;k<4;++k) ordinate_slots[k]=layout.slot(mul(count,8));
            v.ordinate_count=4;
        }
        result->buffer=std::make_unique<Buffer>(c,layout.bytes); auto& output=*result->buffer;
        require(!private_wkb || output.logical_bytes<=UINTPTR_MAX-reinterpret_cast<uintptr_t>(output.address),
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"private export output base extent differs");
        auto* bitmap=at<uint32_t>(output,validity_offset);

        Layout write_layout; uint64_t ring_bytes_offset=0,boxes_offset=0,segmented_offset=0,reduce_offset=0,total_offset=0;
        uint64_t segmented_bytes=0,reduce_bytes=0;
        if (is_wkb && !wkb_storage && geometry.kind!=CUGEO_GEOMETRY_CUDA_POINT) ring_bytes_offset=write_layout.slot(mul(rings,8));
        if (bbox) {
            launch(cugeo_geometry_cuda_cpp_export_bbox_scratch(count,&segmented_bytes,&reduce_bytes,c->stream),"bbox scratch query failed");
            boxes_offset=write_layout.slot(mul(count,sizeof(cugeo_geometry_cuda_cpp_export_box)));
            segmented_offset=write_layout.slot(segmented_bytes); reduce_offset=write_layout.slot(reduce_bytes);
            total_offset=write_layout.slot(sizeof(cugeo_geometry_cuda_cpp_export_box));
        }
        std::unique_ptr<Buffer> copy_workspace;
        uint64_t copy_bytes=0;
        if (private_wkb) {
            const auto live=[&](const Buffer& buffer,const void* pointer,uint64_t bytes) {
                const auto base=reinterpret_cast<uintptr_t>(buffer.address),address=reinterpret_cast<uintptr_t>(pointer);
                require(!bytes || (pointer && base<=address && address-base<=buffer.logical_bytes &&
                    bytes<=buffer.logical_bytes-(address-base) && bytes<=UINTPTR_MAX-address),
                    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"private export live byte extent differs");
            };
            live(*g.buffer,geometry.wkb.payload,geometry.wkb.payload_bytes);
            live(output,at<uint8_t>(output,payload_offset),payload_bytes);
            live(output,at<int64_t>(output,offset_slots[0]),mul(add(count,1),8));
            live(output,bitmap,cugeo_geometry_cuda_cpp_export_validity_bytes(count));
            launch(cugeo_geometry_cuda_cpp_wkb_copy_scratch(program,certified,&copy_bytes,c->stream),"private copy query failed");
            if (certified.words) try { copy_workspace=std::make_unique<Buffer>(c,copy_bytes ? copy_bytes : 1); }
            catch (const Failure& error) { if (error.status!=CUGEO_GEOMETRY_CUDA_CAPACITY) throw; }
        }
        Buffer write_scratch(c,write_layout.bytes);
        cugeo_geometry_cuda_cpp_export_box bounds{};
        {
            Drain drain{c};
            if (count) launch(cugeo_geometry_cuda_cpp_export_validity(&geometry,first,count,bbox ? 1u : 0u,bitmap,c->stream,
                                                        &stats->kernel_launches),"export validity launch failed");
            if (order_key) {
                launch(cugeo_geometry_cuda_cpp_export_order_key_write(&geometry,first,count,g.identity.srid,width,plan_device,vertices,
                                                        sizes,
                                                        at<uint8_t>(output,offset_slots[0]),
                                                        at<uint8_t>(output,payload_offset),
                                                        at<uint64_t>(write_scratch,ring_bytes_offset),c->stream,
                                                        &stats->kernel_launches),"order key export launch failed");
            } else if (private_wkb) {
                launch(cugeo_geometry_cuda_cpp_wkb_execute(geometry.wkb,count,program,certified,
                    at<int64_t>(output,offset_slots[0]),at<uint8_t>(output,payload_offset),
                    copy_workspace ? copy_workspace->address : nullptr,copy_bytes,wkb.big_endian!=0,c->stream,
                    &stats->kernel_launches,&stats->primitive_calls),"certified WKB execution failed");
            } else if (is_text) {
                launch(cugeo_geometry_cuda_cpp_export_wkt_write(&geometry,first,count,&wkt,plan_device,wkb_storage ? vertex_bound : g.kind==CUGEO_GEOMETRY_CUDA_POINT ? 0 : vertices,
                                                  sizes,at<uint64_t>(scratch,vertex_text_offset),
                                                  wkb_storage || g.kind==CUGEO_GEOMETRY_CUDA_POINT ? nullptr : at<uint8_t>(scratch,ring_dimensions_offset),
                                                  at<uint8_t>(output,offset_slots[0]),at<uint8_t>(output,payload_offset),
                                                  at<uint64_t>(write_scratch,ring_bytes_offset),wkb_storage ? &records : nullptr,c->stream,
                                                  &stats->kernel_launches),"WKT export launch failed");
            } else if (is_wkb) {
                launch(cugeo_geometry_cuda_cpp_export_wkb_write(&geometry,first,count,&wkb,plan_device,vertices,sizes,
                                                  at<uint8_t>(output,offset_slots[0]),at<uint8_t>(output,payload_offset),
                                                  at<uint64_t>(write_scratch,ring_bytes_offset),nullptr,c->stream,
                                                  &stats->kernel_launches),"WKB export launch failed");
            } else if (!bbox) {
                for (uint32_t k=0;k<v.depth;++k)
                    launch(cugeo_geometry_cuda_cpp_export_offsets(levels[k].chain,levels[k].length,levels[k].start,levels[k].n,levels[k].base,
                                                    at<uint8_t>(output,offset_slots[k]),width,c->stream,&stats->kernel_launches),
                           "GeoArrow offsets export launch failed");
                uint32_t slots[4]; double* ordinates[4];
                for (uint32_t k=0;k<v.ordinate_count;++k) {
                    slots[k]=dimension==CUGEO_GEOMETRY_CUDA_XYM && k==2 ? 3 : k; ordinates[k]=at<double>(output,ordinate_slots[k]);
                }
                if (family==1)
                    launch(cugeo_geometry_cuda_cpp_export_point_rows(&geometry,first,count,v.ordinate_count,slots,ordinates,c->stream,
                                                       &stats->kernel_launches),
                           "GeoArrow Point export launch failed");
                else if (part_points)
                    launch(cugeo_geometry_cuda_cpp_export_part_points(&geometry,plan.parts_begin,plan.parts_end,v.ordinate_count,
                                                        slots,ordinates,c->stream,&stats->kernel_launches),
                           "GeoArrow MultiPoint export launch failed");
                else
                    launch(cugeo_geometry_cuda_cpp_export_coordinates(&geometry,plan.vertices_begin,plan.vertices_end,v.ordinate_count,
                                                        slots,ordinates,c->stream,&stats->kernel_launches),
                           "GeoArrow coordinate export launch failed");
            } else {
                auto* total_box=at<cugeo_geometry_cuda_cpp_export_box>(write_scratch,total_offset);
                launch(cugeo_geometry_cuda_cpp_export_bbox(&geometry,first,count,at<cugeo_geometry_cuda_cpp_export_box>(write_scratch,boxes_offset),
                                             at<double>(output,ordinate_slots[0]),at<double>(output,ordinate_slots[1]),
                                             at<double>(output,ordinate_slots[2]),at<double>(output,ordinate_slots[3]),
                                             total_box,at<uint8_t>(write_scratch,segmented_offset),segmented_bytes,
                                             at<uint8_t>(write_scratch,reduce_offset),reduce_bytes,c->stream,
                                             &stats->kernel_launches,&stats->primitive_calls),"bbox export launch failed");
                download(c,&bounds,total_box,sizeof(bounds));
            }
            drain.retire();
        }
        if (bbox) { stats->d2h_bytes=add(stats->d2h_bytes,sizeof(bounds)); stats->scalar_reads=add(stats->scalar_reads,1); }

        v.validity=null_count ? reinterpret_cast<const uint8_t*>(bitmap) : nullptr;
        for (uint32_t k=0;k<3;++k) v.offsets[k]=(is_wkb ? k==0 : k<v.depth) ? at<uint8_t>(output,offset_slots[k]) : nullptr;
        for (uint32_t k=0;k<v.ordinate_count;++k) v.ordinates[k]=at<double>(output,ordinate_slots[k]);
        if (is_wkb) { v.payload=at<uint8_t>(output,payload_offset); v.payload_bytes=payload_bytes; }
        if (info) {
            info->type_mask=plan.type_mask; info->reserved0=0; info->rows=count; info->null_count=plan.null_count;
            info->empty_count=plan.empty_count; info->payload_bytes=payload_bytes;
            info->allocation_bytes=output.page ? output.extent : output.bytes;
            info->allocation_base=output.address;
            const bool bounded=bbox && count-plan.null_count-plan.empty_count>0;
            const double nan=std::numeric_limits<double>::quiet_NaN();
            info->bounds[0]=bounded ? bounds.xmin : nan; info->bounds[1]=bounded ? bounds.ymin : nan;
            info->bounds[2]=bounded ? bounds.xmax : nan; info->bounds[3]=bounded ? bounds.ymax : nan;
        }
        if (private_wkb) stats->primitive_scratch_bytes=add(scan_bytes,copy_workspace ? copy_bytes : 0);
        stats->retained_bytes=output.bytes; stats->scratch_bytes=pin_bytes({&scratch,&write_scratch,copy_workspace.get()});
        stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&scratch,&write_scratch,copy_workspace.get()});
        stats->observed_peak=sample_residency ? driver_memory().residency() : 0;
        *view=v; *out=result.release();
    });
}
}
