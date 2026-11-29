// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fragment_internal.hpp"
#include "../device/proximity.h"
#include <cstring>
namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
uint64_t row_index(uint32_t mode,bool left,uint64_t row,const uint64_t* indices) {
    if (mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED) return indices[row];
    return mode==(left ? CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT : CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT) ? 0 : row;
}
[[noreturn]] void proximity_crs(Context* c,Geometry* left,Geometry* right,uint64_t li,uint64_t ri,const Operands& operands,uint8_t* scratch,cugeo_geometry_cuda_stats* stats) {
    auto family=[&](Geometry* g,uint64_t row) -> const char* {
        if (g->kind==CUGEO_GEOMETRY_CUDA_POINT) return "Point";
        uint8_t kind=0; download(c,&kind,operand_byte(c,g->zones.families,operands.mapping(g),row,scratch,stats),1); synchronize(c);
        ++stats->scalar_reads; ++stats->d2h_bytes; return region_family_name(kind);
    };
    const auto* lf=family(left,li); const auto* rf=family(right,ri);
    const auto ls=observed_label(c,left->kind==CUGEO_GEOMETRY_CUDA_POINT ? left->points.row_srid : left->zones.row_srid,left->identity.srid,li,stats);
    const auto rs=observed_label(c,right->kind==CUGEO_GEOMETRY_CUDA_POINT ? right->points.row_srid : right->zones.row_srid,right->identity.srid,ri,stats);
    char message[256]; std::snprintf(message,sizeof(message),"LWGEOM_dwithin: Operation on mixed SRID geometries (%s, %d) != (%s, %d)",lf,ls,rf,rs);
    throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,message);
}
}
cugeo_geometry_cuda_status evaluate_dwithin_pairs(void* context,void* left_resource,void* right_resource,const cugeo_geometry_cuda_dwithin_pairs_request* request,void* cancel,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* left=static_cast<Geometry*>(left_resource); auto* right=static_cast<Geometry*>(right_resource);
        Scope scope(c); submitted(cugeo_geometry_cuda_cpp_proximity_ready());
        Operands operands(c, stats);
        const auto &radius = request->radius;
        const bool radius_valid = radius.mode == CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR || radius.scalar_validity;
        operands.pairs(left, right, radius_valid ? request->pair_count : 0, request->left_indices,
                       request->right_indices, 0, request->mode == CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT ? 0 : 1, 0,
                       request->mode == CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT ? 0 : 1,
                       radius.mode == CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR ? radius.host_validity : nullptr,
                       static_cast<CUstream>(c->stream), true);
        const auto left_points=operands.points(left);
        const auto right_points=operands.points(right);
        const auto region_view=operands.zones(left->kind==CUGEO_GEOMETRY_CUDA_REGION ? left : right);
        const bool pp=left->kind==CUGEO_GEOMETRY_CUDA_POINT && right->kind==CUGEO_GEOMETRY_CUDA_POINT;
        const bool reverse=left->kind==CUGEO_GEOMETRY_CUDA_REGION;
        auto* points=reverse ? right : left; auto* regions=reverse ? left : right;
        if (!pp) require_point_region_families(regions->family_mask);
        auto mode=request->mode;
        if (reverse && mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT) mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT;
        else if (reverse && mode==CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT) mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT;
        const bool mapped=request->mode==CUGEO_GEOMETRY_CUDA_PAIR_INDEXED,per_pair=request->radius.mode==CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR;
        stats->runtime_baseline=c->residency(); AllocationPlan plan(c,stats);
        const auto tile=std::min(c->options.point_tile,request->pair_count);
        Layout layout;
        const auto values_offset=layout.slot(per_pair ? mul(tile,8) : 0);
        const auto state_offset=layout.slot(pp ? 0 : mul(tile,cugeo_geometry_cuda_cpp_proximity_state_bytes()));
        const auto control_offset=layout.slot(sizeof(cugeo_geometry_cuda_proximity_control));
        operands.retain_staging(request->pair_count,layout.bytes);
        const auto left_offset=layout.slot(mapped && !operands.staging ? mul(tile,8) : 0);
        const auto right_offset=layout.slot(mapped && !operands.staging ? mul(tile,8) : 0);
        const auto validity_offset=layout.slot(per_pair && !operands.staging ? tile : 0);
        auto result=make_result(c,CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS,request->pair_count);
        Buffer scratch(c,layout.bytes); Drain drain{c};
        auto* lm=at<uint64_t>(scratch,left_offset); auto* rm=at<uint64_t>(scratch,right_offset);
        auto* radii=at<double>(scratch,values_offset); auto* validity=at<uint8_t>(scratch,validity_offset);
        auto* states=at<uint8_t>(scratch,state_offset); auto* control=at<cugeo_geometry_cuda_proximity_control>(scratch,control_offset);
        stats->scratch_bytes=pin_bytes({&scratch,operands.staging.get()}); stats->retained_bytes=result->buffer->bytes;
        for (uint64_t base=0;base<request->pair_count;) {
            checkpoint(cancel); const auto n=std::min(tile,request->pair_count-base);
            if (operands.staging) {
                operands.stage(base,n);
                lm=const_cast<uint64_t*>(operands.staged_left);
                rm=const_cast<uint64_t*>(operands.staged_right);
                validity=const_cast<uint8_t*>(operands.staged_valid);
            }
            if (mapped && !operands.staging) {
                upload(c,lm,request->left_indices+base,mul(n,8)); upload(c,rm,request->right_indices+base,mul(n,8));
                stats->h2d_bytes=add(stats->h2d_bytes,mul(n,16));
            }
            if (per_pair) {
                upload(c,radii,request->radius.host_values+base,mul(n,8));
                stats->h2d_bytes=add(stats->h2d_bytes,mul(n,8));
                if (!operands.staging) {
                    upload(c,validity,request->radius.host_validity+base,n);
                    stats->h2d_bytes=add(stats->h2d_bytes,n);
                }
            }
            const cugeo_geometry_cuda_pair_domain domain{mode,0,mapped ? (reverse ? rm : lm) : nullptr,mapped ? (reverse ? lm : rm) : nullptr};
            cugeo_geometry_cuda_proximity_threshold threshold{}; threshold.mode=per_pair; threshold.scalar_valid=request->radius.scalar_validity;
            if (per_pair) { threshold.values=radii; threshold.validity=validity; }
            else if (threshold.scalar_valid) std::memcpy(&threshold.scalar,&request->radius.scalar_value,sizeof(double));
            if (pp) submitted(cugeo_geometry_cuda_cpp_proximity_points(&left_points,&right_points,&domain,&threshold,base,n,
                static_cast<uint8_t*>(result->values),result->validity,control,cugeo_geometry_cuda_proximity_grid_blocks,c->stream));
            else submitted(cugeo_geometry_cuda_cpp_proximity_regions_start(reverse ? &right_points : &left_points,&region_view,&domain,&threshold,base,n,states,
                static_cast<uint8_t*>(result->values),result->validity,control,cugeo_geometry_cuda_proximity_grid_blocks,c->stream));
            ++stats->kernel_launches;
            cugeo_geometry_cuda_proximity_control host{};
            auto read=[&] {
                download(c,&host,control,sizeof(host)); synchronize(c);
                stats->d2h_bytes=add(stats->d2h_bytes,sizeof(host)); ++stats->scalar_reads;
                const auto first=std::min({host.bad_input_row,host.radius_error_row,host.crs_error_row});
                if (first==UINT64_MAX) return;
                require(first!=host.bad_input_row,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid device DWithin pair geometry or radius validity");
                require(first!=host.radius_error_row,CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,"Tolerance cannot be less than zero\n");
                const auto li=row_index(request->mode,true,first,request->left_indices),ri=row_index(request->mode,false,first,request->right_indices);
                proximity_crs(c,left,right,li,ri,operands,reinterpret_cast<uint8_t*>(control),stats);
            };
            read();
            while (host.pending) {
                checkpoint(cancel); submitted(cugeo_geometry_cuda_cpp_proximity_regions_step(reverse ? &right_points : &left_points,&region_view,base,n,c->options.work_per_launch,
                    states,static_cast<uint8_t*>(result->values),control,cugeo_geometry_cuda_proximity_grid_blocks,c->stream)); ++stats->kernel_launches; read();
            }
            stats->candidate_pairs=add(stats->candidate_pairs,host.candidates); stats->matched_pairs=add(stats->matched_pairs,host.matches); base+=n;
        }
        checkpoint(cancel); result->length=request->pair_count; stats->output_count=result->length;
        stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&scratch,operands.staging.get()}); stats->observed_peak=c->observed_residency();
        *out=result.release();
    });
}
}
