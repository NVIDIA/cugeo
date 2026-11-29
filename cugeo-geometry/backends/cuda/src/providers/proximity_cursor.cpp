// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fragment_internal.hpp"
#include "proximity_error.hpp"
#include "../fragments/proximity_query.h"
namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_query_control read_proximity(Context* c,cugeo_geometry_cuda_query_control* control,cugeo_geometry_cuda_stats* stats) {
    cugeo_geometry_cuda_query_control host{}; download(c,&host,control,sizeof(host)); synchronize(c);
    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(host)); ++stats->scalar_reads;
    proximity_control_error(host.error); return host;
}
bool proximity_preflight(Context* c,const cugeo_geometry_cuda_rt_points* points,const Prepared& prepared,const cugeo_geometry_cuda_prepared_request& request,
    cugeo_geometry_cuda_query_control* control,void* cancel,cugeo_geometry_cuda_stats* stats) {
    const auto& domain=prepared.domain;
    if (!request.radius.scalar_validity || !domain.point_count || !domain.region_count) return false;
    const auto& zones=prepared.view.regions;
    if (points->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || zones.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) {
        const auto bounds=label_bounds(c,std::array<cugeo_geometry_cuda_srid_domain,2>{{{points->states,points->row_srid,points->identity.srid,0,domain.point_begin,domain.point_count,nullptr,points->operand_rows},{zones.states,zones.row_srid,zones.identity.srid,0,domain.region_begin,domain.region_count,nullptr,zones.operand_rows}}},stats);
        if (bounds[0].min_row==UINT64_MAX || bounds[1].min_row==UINT64_MAX) return false;
        require(!(request.radius.scalar_value<0),CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,"Tolerance cannot be less than zero\n");
        if (auto bad=label_mismatch(bounds)) {
            const auto family=observed_value(c,zones.families,bad->right_row,stats,zones.operand_rows);
            crs_error(CUGEO_GEOMETRY_CUDA_DWITHIN,request.operand_order,bad->left,bad->right,family);
        }
        return true;
    }
    uint64_t pi=0,zi=0; cugeo_geometry_cuda_query_control host{}; host.first_point=host.first_region=UINT64_MAX;
    while ((pi<domain.point_count && host.first_point==UINT64_MAX) || (zi<domain.region_count && host.first_region==UINT64_MAX)) {
        const auto pn=host.first_point==UINT64_MAX ? std::min(c->options.point_tile,domain.point_count-pi) : 0;
        const auto zn=host.first_region==UINT64_MAX ? std::min(c->options.point_tile,domain.region_count-zi) : 0;
        checkpoint(cancel); submitted(cugeo_geometry_cuda_cpp_query_guard(points,&prepared.view,domain.point_begin+pi,pn,
            domain.region_begin+zi,zn,CUGEO_GEOMETRY_CUDA_DWITHIN,control,c->stream)); ++stats->kernel_launches;
        pi+=pn; zi+=zn; host=read_proximity(c,control,stats);
        if (host.first_point!=UINT64_MAX && host.first_region!=UINT64_MAX) {
            require(!(request.radius.scalar_value<0),CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,"Tolerance cannot be less than zero\n");
            if (points->identity.srid!=prepared.view.regions.identity.srid) {
                uint8_t family=0; download(c,&family,prepared.view.regions.families+host.first_region,1);
                synchronize(c); ++stats->d2h_bytes; ++stats->scalar_reads;
                const bool reverse=request.operand_order==CUGEO_GEOMETRY_CUDA_REGION_POINT;
                const char* region=region_family_name(family);
                const auto ps=points->identity.srid,zs=prepared.view.regions.identity.srid;
                char message[256]; std::snprintf(message,sizeof(message),"LWGEOM_dwithin: Operation on mixed SRID geometries (%s, %d) != (%s, %d)",
                    reverse ? region : "Point",reverse ? zs : ps,reverse ? "Point" : region,reverse ? ps : zs);
                throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,message);
            }
            return true;
        }
        if ((pi==domain.point_count && host.first_point==UINT64_MAX) || (zi==domain.region_count && host.first_region==UINT64_MAX)) return false;
    }
    return false;
}
}
