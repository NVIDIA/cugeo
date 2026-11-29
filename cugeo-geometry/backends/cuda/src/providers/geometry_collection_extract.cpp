// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: stream-ordered extraction, retained plans and exact batch publication.
// Does not own: the record walk or device passes (device/collection_extract.cu).
#include "cuda_cpp_internal.hpp"
#include "../device/collection_extract.h"

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
cugeo_geometry_cuda_cpp_wkb_view allocate_view(Layout& layout,Buffer* buffer,uint64_t rows,uint64_t bytes,uint64_t claims,bool mapped) {
    cugeo_geometry_cuda_cpp_wkb_view v{};
    v.rows=rows;v.offsets_bytes=mul(add(rows,1),8);v.payload_bytes=bytes;v.nan_points_bytes=mul(claims,8);
    v.states_bytes=v.dimensions_bytes=v.families_bytes=rows;
    const auto offsets=layout.slot(v.offsets_bytes),payload=layout.slot(bytes),states=layout.slot(rows),
        dimensions=layout.slot(rows),families=layout.slot(rows),points=layout.slot(v.nan_points_bytes),
        ends=layout.slot(mapped ? mul(rows,8) : 0);
    if (buffer) {
        v.offsets=at<int64_t>(*buffer,offsets);v.payload=at<uint8_t>(*buffer,payload);
        v.states=at<uint8_t>(*buffer,states);v.dimensions=at<uint8_t>(*buffer,dimensions);
        v.families=at<uint8_t>(*buffer,families);v.nan_points=claims ? at<uint64_t>(*buffer,points) : nullptr;
        v.ends=mapped ? at<int64_t>(*buffer,ends) : nullptr;
    }
    return v;
}
}
cugeo_geometry_cuda_status geometry_collection_extract_device(void* context,void* resource,
    const cugeo_geometry_cuda_cuda_geometry_collection_extract_desc* request,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);Scope scope(c);
        const auto& input=*static_cast<Geometry*>(resource);const auto& in=*request;const auto rows=in.count;
        assurance(input.identity);assurance(in.identity);
        require(input.identity.srid==in.identity.srid && input.identity.srid_mode==in.identity.srid_mode,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"an extracted geometry keeps its input's SRID");
        require(rows<(uint64_t(1)<<56),CUGEO_GEOMETRY_CUDA_CAPACITY,"collection extract exceeds the row domain");
        if (!in.rows) require(!in.rows_bytes && rows<=input.rows,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"collection extract count exceeds input");
        else {
            require(in.rows_bytes==mul(rows,8) && reinterpret_cast<uintptr_t>(in.rows)%8==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "collection extract row span/extent mismatch");
            device_span(c,in.rows,in.rows_bytes);
        }
        require(in.selected_bytes==(in.selected ? rows : 0),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"collection extract selection span/extent mismatch");
        if (in.selected) device_span(c,in.selected,in.selected_bytes);
        require(in.device_ordinal==c->options.device_ordinal && in.cuda_context==c->context,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
                "collection extract context/device mismatch");
        require(in.failure && reinterpret_cast<uintptr_t>(in.failure)%8==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "collection extract needs an aligned failure word");
        device_span(c,in.failure,8);stream_owner(c,in.producer_stream);
        Event ready;driver(cuEventRecord(ready.value,in.producer_stream));
        auto* stream=static_cast<CUstream>(c->stream);driver(cuStreamWaitEvent(stream,ready.value,0));
        stats->runtime_baseline=c->residency();AllocationPlan allocation(c,stats);
        auto result=std::make_unique<Geometry>();result->image=std::make_unique<WkbImage>();
        cugeo_geometry_cuda_cpp_extract_request r{};
        if (input.wkb) r.input=input.physical ? *input.physical : input.wkb->view;
        else { *result->image=wkb_image(c,input,stats,true);r.input=result->image->view; }
        const bool indirect=in.rows || input.row_map;
        r.count=indirect ? r.input.rows : rows;r.family=in.family;r.failure=input.import_failure;
        const auto physical_rows=r.count;
        const auto payload_bound=add(r.input.payload_bytes,mul(physical_rows,37));
        const auto component_bound=add(r.input.payload_bytes/5,physical_rows),claim_bound=r.input.nan_points_bytes/8;
        require(payload_bound<=uint64_t(INT64_MAX),CUGEO_GEOMETRY_CUDA_CAPACITY,"collection extract exceeds Int64 payload");
        uint64_t scan_bytes=0,logical_scan=0;
        launched(cugeo_geometry_cuda_cpp_extract_scan_scratch(add(physical_rows,1),&scan_bytes,c->stream),"extract scan query failed");
        launched(cugeo_geometry_cuda_cpp_extract_scan_scratch(add(rows,1),&logical_scan,c->stream),"extract map scan query failed");
        scan_bytes=std::max(scan_bytes,logical_scan);
        Layout work;
        const auto plan_offset=work.slot(mul(add(physical_rows,1),sizeof(cugeo_geometry_cuda_cpp_extract_plan))),
            refused_offset=work.slot(8),map_offset=work.slot(mul(rows,8)),
            demand_offset=work.slot(mul((physical_rows+3)/4,4)),
            logical_offset=work.slot(mul(add(rows,1),sizeof(cugeo_geometry_cuda_cpp_extract_plan))),scan_offset=work.slot(scan_bytes),
            publication_offset=work.slot(sizeof(WkbPublication));
        result->evidence=std::make_unique<Buffer>(c,work.bytes);auto& evidence=*result->evidence;
        auto* plan=at<cugeo_geometry_cuda_cpp_extract_plan>(evidence,plan_offset);
        auto* logical_plan=at<cugeo_geometry_cuda_cpp_extract_plan>(evidence,logical_offset);
        auto* refused=at<unsigned long long>(evidence,refused_offset);auto* map=at<uint64_t>(evidence,map_offset);
        auto* demand=at<uint8_t>(evidence,demand_offset);auto* publication=at<WkbPublication>(evidence,publication_offset);
        Layout layout;allocate_view(layout,nullptr,physical_rows,payload_bound,claim_bound,false);
        const auto logical_start=layout.bytes;
        if (indirect) allocate_view(layout,nullptr,rows,0,0,true);
        result->buffer=std::make_unique<Buffer>(c,layout.bytes);
        Layout positions;auto physical=allocate_view(positions,result->buffer.get(),physical_rows,payload_bound,claim_bound,false);
        positions.bytes=logical_start;auto logical=indirect ? allocate_view(positions,result->buffer.get(),rows,0,0,true) : physical;
        logical.payload=physical.payload;logical.payload_bytes=payload_bound;
        logical.nan_points=physical.nan_points;logical.nan_points_bytes=physical.nan_points_bytes;
        physical.payload_size=logical.payload_size=&plan[physical_rows].bytes;
        physical.nan_points_count=logical.nan_points_count=&plan[physical_rows].claims;
        physical.failure=logical.failure=&publication->failure;
        Drain drain{c};
        driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(refused),255,8,stream));
        driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(demand),0,mul((physical_rows+3)/4,4),stream));
        if (indirect) {
            auto mapped=r;mapped.rows=in.rows;mapped.selected=in.selected;mapped.count=rows;
            const auto* states=input.wkb ? input.wkb->view.states : result->image->view.states;
            launched(cugeo_geometry_cuda_cpp_extract_demand(mapped,input.rows,input.row_map,states,map,demand,refused,c->stream,
                                             &stats->kernel_launches),"extract demand failed");
        }
        r.selected=indirect ? demand : in.selected;
        launched(cugeo_geometry_cuda_cpp_extract_plan_rows(r,plan,refused,c->stream,&stats->kernel_launches),"extract plan failed");
        launched(cugeo_geometry_cuda_cpp_extract_scan(plan,add(physical_rows,1),at<uint8_t>(evidence,scan_offset),scan_bytes,c->stream,
                                       &stats->primitive_calls),"extract scan failed");
        launched(cugeo_geometry_cuda_cpp_extract_publish(plan,physical_rows,refused,input.import_failure,nullptr,&publication->failure,
                                          c->stream,&stats->kernel_launches),"extract failure publication failed");
        uint64_t copy_bytes=0;
        launched(cugeo_geometry_cuda_cpp_extract_write(r,plan,physical,component_bound,nullptr,nullptr,nullptr,nullptr,&copy_bytes,
                                        c->stream,nullptr,nullptr),"extract copy query failed");
        Layout copies;const auto sources=copies.slot(mul(component_bound,8)),destinations=copies.slot(mul(component_bound,8)),
            sizes=copies.slot(mul(component_bound,8)),copy=copies.slot(copy_bytes);
        result->write_scratch=std::make_unique<Buffer>(c,copies.bytes);auto& scratch=*result->write_scratch;
        launched(cugeo_geometry_cuda_cpp_extract_write(r,plan,physical,component_bound,at<const uint8_t*>(scratch,sources),
                  at<uint8_t*>(scratch,destinations),at<uint64_t>(scratch,sizes),at<uint8_t>(scratch,copy),&copy_bytes,
                  c->stream,&stats->kernel_launches,&stats->primitive_calls),"extract write failed");
        if (indirect) {
        launched(cugeo_geometry_cuda_cpp_extract_map(physical,logical,map,logical_plan,c->stream,&stats->kernel_launches),"extract map failed");
        launched(cugeo_geometry_cuda_cpp_extract_scan(logical_plan,add(rows,1),at<uint8_t>(evidence,scan_offset),scan_bytes,c->stream,
                                       &stats->primitive_calls),"extract map scan failed");
        } else logical_plan=plan;
        launched(cugeo_geometry_cuda_cpp_wkb_validate(logical,in.identity.srid,&publication->validation,c->stream,&stats->kernel_launches),
                 "extract validation failed");
        launched(cugeo_geometry_cuda_cpp_extract_publish(logical_plan,rows,refused,input.import_failure,&publication->validation,
                                          &publication->failure,c->stream,&stats->kernel_launches),"extract publication failed");
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(&publication->claims),
                                reinterpret_cast<CUdeviceptr>(&logical_plan[rows].claims),8,stream));
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(&publication->logical_bytes),
                                reinterpret_cast<CUdeviceptr>(&logical_plan[rows].bytes),8,stream));
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(in.failure),reinterpret_cast<CUdeviceptr>(&publication->failure),8,stream));
        cugeo_geometry_cuda_cpp_wkb_summary bounds{};bounds.root_facts=(1u<<(in.family-1))|(1u<<(in.family+2));
        bounds.axes_mask=bounds.present_axes=input.axes_mask;bounds.fields=bounds.max_fields=payload_bound/4;
        result->storage=Geometry::Storage::Wkb;result->kind=CUGEO_GEOMETRY_CUDA_WKB;result->rows=rows;result->identity=in.identity;
        result->wkb=std::make_unique<Geometry::Wkb>(Geometry::Wkb{logical,bounds});if (indirect) result->physical=physical;
        result->row_map=indirect ? map : nullptr;result->row_plan=logical_plan;result->publication=publication;
        if (!input.import_failure) {
            if (input.wkb) result->mapped_row_bytes=std::max(uint64_t(37),input.wkb->summary.max_row_bytes);
            else if (input.kind==CUGEO_GEOMETRY_CUDA_POINT) result->mapped_row_bytes=37;
        }
        result->family_mask=result->present_family_mask=bounds.families();
        result->axes_mask=result->present_axes_mask=bounds.axes_mask;
        result->import_failure=&publication->failure;result->allocation_evidence=c->owned_evidence();
        enqueue_labels(c,input,*result,stats,in.rows);
        result->completion.record(c);driver(cuStreamWaitEvent(in.producer_stream,result->completion.value,0));drain.deferred();
        stats->retained_bytes=pin_bytes({result->buffer.get(),result->label_storage.get(),result->evidence.get(),result->write_scratch.get(),result->image->buffer.get(),result->image->scratch.get(),result->image->ring_bytes.get()});
        stats->output_count=rows;stats->context_owned_device_bytes=c->owned;stats->observed_peak=c->observed_residency();
        *out=result.release();
    });
}

void resolve_extraction(Context* c,Geometry& g,cugeo_geometry_cuda_diagnostic* d) {
    if (!g.publication) return;
    Scope scope(c);WkbPublication facts{};
    { Drain drain{c};download(c,&facts,g.publication,sizeof(facts));drain.retire(); }
    const auto status=stream_failure_status(facts.failure,d);
    if (status) throw Failure(status,d ? d->message : "extraction failed");
    if (g.wkb->view.ends) {
        Layout layout;allocate_view(layout,nullptr,g.rows,facts.logical_bytes,facts.claims,false);
        auto output=std::make_unique<Buffer>(c,layout.bytes);Layout positions;
        auto view=allocate_view(positions,output.get(),g.rows,facts.logical_bytes,facts.claims,false);
        view.row_srid=g.row_labels();
        uint64_t copy_bytes=0;
        launched(cugeo_geometry_cuda_cpp_extract_compact(g.wkb->view,view,g.row_plan,nullptr,nullptr,nullptr,nullptr,&copy_bytes,
                                          c->stream,nullptr,nullptr),"extract compaction query failed");
        Layout work;const auto sources=work.slot(mul(g.rows,8)),destinations=work.slot(mul(g.rows,8)),
            sizes=work.slot(mul(g.rows,8)),copy=work.slot(copy_bytes);
        auto scratch=std::make_unique<Buffer>(c,work.bytes);
        Drain drain{c};
        launched(cugeo_geometry_cuda_cpp_extract_compact(g.wkb->view,view,g.row_plan,at<const uint8_t*>(*scratch,sources),
                  at<uint8_t*>(*scratch,destinations),at<uint64_t>(*scratch,sizes),at<uint8_t>(*scratch,copy),&copy_bytes,
                  c->stream,nullptr,nullptr),"extract compaction failed");
        g.compaction_source=std::move(g.buffer);g.buffer=std::move(output);
        g.write_scratch=std::move(scratch);g.wkb->view=view;
        g.completion.record(c);drain.deferred();
    } else {
        g.wkb->view.payload_bytes=facts.logical_bytes;
        g.wkb->view.nan_points_bytes=mul(facts.claims,8);
        g.wkb->view.payload_size=g.wkb->view.nan_points_count=g.wkb->view.failure=nullptr;
    }
    g.wkb->summary=facts.validation.summary;
    g.wkb->summary.payload_bytes=facts.logical_bytes;const auto& summary=g.wkb->summary;
    g.family_mask=g.present_family_mask=summary.families();g.axes_mask=summary.axes_mask;
    g.present_axes_mask=summary.present_axes;g.parts=summary.parts;g.rings=summary.rings;
    g.vertices=summary.vertices;g.empty_parts=summary.empty_parts;
    g.physical.reset();g.row_map=nullptr;g.publication=nullptr;g.import_failure=nullptr;
}
}
