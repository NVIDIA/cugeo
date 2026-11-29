// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pair_rows.hpp"
#include "../device/point_region.h"
namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
// `domain`'s maps are host arrays staged per tile into bounded scratch, or,
// with device_maps, device spans the caller has range-checked, read in place.
void evaluate_domain(Context* c,const cugeo_geometry_cuda_rt_points& p,const cugeo_geometry_cuda_rt_zones& zones,uint64_t pair_count,uint32_t operation,uint32_t order,
                     const cugeo_geometry_cuda_pair_domain& domain,bool device_maps,Operands* operands,void** out,cugeo_geometry_cuda_stats* stats) {
        launched(cugeo_geometry_cuda_cpp_classification_ready(), "classifier readiness/local-memory check failed");
        stats->runtime_baseline=c->residency(); AllocationPlan plan(c,stats);
        const uint64_t tile=std::min(c->options.point_tile,pair_count);
        Layout layout;
        const bool region_mapped=domain.mode==0 || domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
        const bool point_mapped=domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
        const auto states_offset=layout.slot(mul(tile,cugeo_geometry_cuda_cpp_classification_state_bytes()));
        const auto control_offset=layout.slot(sizeof(cugeo_geometry_cuda_classification_control));
        operands->retain_staging(pair_count,layout.bytes);
        const bool region_staged=region_mapped && !device_maps && !operands->staging,point_staged=point_mapped && !device_maps && !operands->staging;
        const auto targets_offset=layout.slot(region_staged ? mul(tile,8) : 0);
        const auto points_offset=layout.slot(point_staged ? mul(tile,8) : 0);
        auto result=make_result(c,CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS,pair_count);
        Buffer scratch(c,layout.bytes); Drain drain{c};
        stats->scratch_bytes=pin_bytes({&scratch,operands->staging.get()}); stats->retained_bytes=result->buffer->bytes;
        auto* targets=at<uint64_t>(scratch,targets_offset); auto* point_indices=at<uint64_t>(scratch,points_offset); auto* states=at<uint8_t>(scratch,states_offset);
        auto* control=at<cugeo_geometry_cuda_classification_control>(scratch,control_offset);
        for (uint64_t base=0;base<pair_count;) {
            const auto n=std::min(tile,pair_count-base);
            auto tile_domain=domain;
            if (operands->staging) {
                operands->stage(base,n);
                tile_domain.region_indices=operands->staged_right;
                tile_domain.point_indices=operands->staged_left;
            }
            if (region_staged) { upload(c,targets,domain.region_indices+base,mul(n,8)); tile_domain.region_indices=targets; stats->h2d_bytes=add(stats->h2d_bytes,mul(n,8)); }
            else if (region_mapped && !operands->staging) tile_domain.region_indices=domain.region_indices+base;
            if (point_staged) { upload(c,point_indices,domain.point_indices+base,mul(n,8)); tile_domain.point_indices=point_indices; stats->h2d_bytes=add(stats->h2d_bytes,mul(n,8)); }
            else if (point_mapped && !operands->staging) tile_domain.point_indices=domain.point_indices+base;
            launched(cugeo_geometry_cuda_cpp_classification_start(&p,&zones,&tile_domain,base,n,operation,order,
                 states,static_cast<uint8_t*>(result->values),result->validity,control,c->stream),
                     "classifier guard launch failed");
            ++stats->kernel_launches;
            cugeo_geometry_cuda_classification_control host{};
            auto read_control=[&] { download(c,&host,control,sizeof(host)); synchronize(c);
                stats->d2h_bytes=add(stats->d2h_bytes,sizeof(host)); ++stats->scalar_reads; };
            read_control();
            if (host.error_row!=UINT64_MAX) {
                uint64_t region=0;
                if (device_maps) {
                    download(c,&region,cugeo_geometry_cuda_cpp_classification_region(states,host.error_row),sizeof(region)); synchronize(c);
                    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(region)); ++stats->scalar_reads;
                } else {
                    const auto row=base+host.error_row;
                    region=region_mapped ? domain.region_indices[row] : (domain.mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION ? 0 : row);
                }
                uint8_t family=0; download(c,&family,operand_byte(c,zones.families,zones.operand_rows,region,reinterpret_cast<uint8_t*>(control),stats),1);
                synchronize(c); ++stats->d2h_bytes; ++stats->scalar_reads;
                uint64_t point=0;
                download(c,&point,cugeo_geometry_cuda_cpp_classification_point(states,host.error_row),sizeof(point));
                synchronize(c);stats->d2h_bytes=add(stats->d2h_bytes,sizeof(point));++stats->scalar_reads;
                crs_error(operation,order,
                    observed_label(c,p.row_srid,p.identity.srid,point,stats,p.operand_rows),
                    observed_label(c,zones.row_srid,zones.identity.srid,region,stats,zones.operand_rows),family);
            }
            while (host.pending) {
                launched(cugeo_geometry_cuda_cpp_classification_step(&p,&zones,base,n,c->options.work_per_launch,operation,order,
                     states,static_cast<uint8_t*>(result->values),control,c->stream),
                         "classifier advance launch failed");
                ++stats->kernel_launches; read_control();
            }
            stats->candidate_pairs=add(stats->candidate_pairs,host.candidates); stats->matched_pairs=add(stats->matched_pairs,host.matches);
            base+=n;
        }
        result->length=pair_count; stats->output_count=result->length;
        stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&scratch,operands->staging.get()});
        stats->observed_peak=c->observed_residency(); *out=result.release();
}
}
cugeo_geometry_cuda_status evaluate_point_region(void* context,void* point_resource,void* region_resource,const cugeo_geometry_cuda_point_region_request* request,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* p=static_cast<Geometry*>(point_resource); auto* z=static_cast<Geometry*>(region_resource);
        Scope scope(c);
        require(request->target_count == p->rows && (!request->target_count || request->targets),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "target span/extent mismatch");
        require(!request->targets || reinterpret_cast<uintptr_t>(request->targets)%8==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned targets");
        for (uint64_t i=0;i<request->target_count;++i)
            require(request->targets[i] == UINT64_MAX || request->targets[i] < z->rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "target index outside original region rows");
        Operands operands(c, stats);
        operands.pairs(p, z, request->target_count, nullptr, request->targets, 0, 1, 0, 1, nullptr,
                       static_cast<CUstream>(c->stream), true,false,false,CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_REGION);
        require_point_region_families(z->family_mask);
        const cugeo_geometry_cuda_pair_domain domain{0,0,nullptr,request->targets};
        auto source=region_source(c,z,stats);
        source.zones=operands.zones(z,source.zones);
        evaluate_domain(c,operands.points(p),source.zones,request->target_count,request->operation,request->operand_order,domain,false,&operands,out,stats);
    });
}
cugeo_geometry_cuda_status evaluate_pairing(void* context,void* point_resource,void* region_resource,const cugeo_geometry_cuda_pairing_request* request,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* p=static_cast<Geometry*>(point_resource); auto* z=static_cast<Geometry*>(region_resource);
        Scope scope(c);
        Operands operands(c, stats);
        operands.pairs(p, z, request->pair_count, request->point_indices, request->region_indices, 0,
                       request->mode == CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT ? 0 : 1, 0,
                       request->mode == CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION ? 0 : 1, nullptr,
                       static_cast<CUstream>(c->stream), true,false,false,CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_REGION);
        require_point_region_families(z->family_mask);
        const cugeo_geometry_cuda_pair_domain domain{request->mode,0,request->point_indices,request->region_indices};
        auto source=region_source(c,z,stats);
        source.zones=operands.zones(z,source.zones);
        evaluate_domain(c,operands.points(p),source.zones,request->pair_count,request->operation,request->operand_order,domain,false,&operands,out,stats);
    });
}
cugeo_geometry_cuda_status evaluate_pairing_device(void* context,void* point_resource,void* region_resource,const cugeo_geometry_cuda_cuda_pairing_desc* request,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* p=static_cast<Geometry*>(point_resource); auto* z=static_cast<Geometry*>(region_resource);
        Scope scope(c);
        const auto& in=*request;
        require(in.point_rows_bytes==mul(in.pair_count,8) && in.region_rows_bytes==mul(in.pair_count,8),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"device pair map span/extent mismatch");
        require(reinterpret_cast<uintptr_t>(in.point_rows)%8==0 && reinterpret_cast<uintptr_t>(in.region_rows)%8==0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned device pair map");
        require(in.device_ordinal==c->options.device_ordinal && in.cuda_context==c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"device pair map context/device mismatch");
        device_span(c,in.point_rows,in.point_rows_bytes);
        device_span(c,in.region_rows,in.region_rows_bytes);
        stream_owner(c,in.producer_stream);
        launched(cugeo_geometry_cuda_cpp_pair_rows_ready(),"pair row range check readiness check failed");
        Event ready;
        driver(cuEventRecord(ready.value,in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
        // Range before the family check, the region source and result
        // admission: the host entry's order.
        if (in.pair_count && !p->wkb && !z->wkb) {
            stats->runtime_baseline=c->residency(); AllocationPlan plan(c,stats);
            Buffer key(c,sizeof(unsigned long long)); Drain drain{c};
            require_pair_rows(c, {in.point_rows, p->rows}, {in.region_rows, z->rows}, in.pair_count,
                              static_cast<unsigned long long *>(key.address), "pair", "Point", "region",
                              stats);
            drain.settled();
        }
        Operands operands(c, stats);
        operands.pairs(p, z, in.pair_count, in.point_rows, in.region_rows, 0, 1, 0, 1, nullptr,
                       in.producer_stream,false,false,true,CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_REGION);
        require_point_region_families(z->family_mask);
        const cugeo_geometry_cuda_pair_domain domain{CUGEO_GEOMETRY_CUDA_PAIR_INDEXED,0,in.point_rows,in.region_rows};
        auto source=region_source(c,z,stats);
        source.zones=operands.zones(z,source.zones);
        evaluate_domain(c,operands.points(p),source.zones,in.pair_count,in.operation,in.operand_order,domain,true,&operands,out,stats);
    });
}
}
