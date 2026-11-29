// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "request_metadata.hpp"
#include "group_key_check.hpp"
namespace {
void validate_geometry_info(const cugeo_geometry_cuda_context* context,
                            const cugeo_geometry_cuda_geometry* geometry,
                            const cugeo_geometry_cuda_geometry_info& value) {
    require(value.struct_size==sizeof(value),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry metadata ABI");
    require(value.provider==context->provider->provider &&
            value.profile==CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry metadata authority");
    require(value.kind==geometry->geometry_kind && value.rows==geometry->rows,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry metadata envelope");
    for (auto word:value.reserved)
        require(word==0,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry metadata reserved field");
    require(!(value.storage_facts & ~uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_COLLECTION_ROOTS_EMPTY)),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry storage facts");
    const auto axes=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ|
                    CUGEO_GEOMETRY_CUDA_AXES_MASK_XYM|CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM;
    require((value.axes_mask&~axes)==0 && (value.rows==0 || value.axes_mask!=0),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry axes evidence");
    require((value.present_axes_mask&~axes)==0 &&
                (value.present_family_mask==0)==(value.present_axes_mask==0),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry present-row evidence");
    if (value.kind == CUGEO_GEOMETRY_CUDA_WKB) {
        require((value.family_mask & ~127u) == 0 && (value.present_family_mask & ~127u) == 0 &&
                    value.empty_parts <= value.parts &&
                    value.parts <= value.wkb_payload_bytes && value.rings <= value.wkb_payload_bytes &&
                    value.vertices <= value.wkb_payload_bytes &&
                    value.wkb_payload_bytes <= uint64_t(INT64_MAX),
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "provider WKB geometry evidence");
    } else if (value.kind == CUGEO_GEOMETRY_CUDA_POINT) {
        require((value.present_family_mask&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT))==0,
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider point geometry present-row evidence");
        require(value.parts==0 && value.rings==0 && value.empty_parts==0 &&
                value.vertices==value.rows &&
                (value.family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_POINT ||
                 (value.rows==0 && value.family_mask==0)),
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider point geometry evidence");
    } else {
        // A mixed column's Point rows are region-layout rows too.
        const auto families=CUGEO_GEOMETRY_CUDA_FAMILY_POINT|CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING|CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|
                            CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING|
                            CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
        // A part that is not ringless holds a ring, and a ring a vertex.
        require(value.kind==CUGEO_GEOMETRY_CUDA_REGION && value.empty_parts<=value.parts &&
                value.parts-value.empty_parts<=value.rings &&
                value.rings<=value.vertices && (value.family_mask&~families)==0 &&
                (value.present_family_mask&~families)==0 &&
                (value.rows==0 || value.family_mask!=0),
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider region geometry evidence");
    }
    require(value.kind == CUGEO_GEOMETRY_CUDA_WKB || !value.wkb_payload_bytes, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "normalized geometry has WKB payload");
    require(value.identity.srid_mode<=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE &&
            (value.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM || value.identity.srid==0) &&
            (value.identity.hi!=0 || value.identity.lo!=0) &&
            value.identity.assurance<=CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID &&
            (value.identity.assurance!=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID ||
             (value.identity.hi==value.identity.assurance_hi &&
              value.identity.lo==value.identity.assurance_lo)),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry identity evidence");
    require(value.allocation_evidence==CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN ||
            value.allocation_evidence==CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry allocation evidence");
}
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_build_info(uint32_t provider,cugeo_geometry_cuda_build_info_t* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { const auto* p=select_provider(provider); descriptor(out);
        require(out->reserved0==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        out->provider=p->provider; out->profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        out->qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED; out->reserved0=0;
        out->implementation=p->name; out->build_contract_json=cugeo_geometry_cuda_rt_backend_contract_json(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_capabilities(uint32_t provider,cugeo_geometry_cuda_capability* out,uint64_t capacity,uint64_t* count,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { const auto* p=select_provider(provider); require(count,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing capability count"); *count=60;
        if (!out && !capacity) return CUGEO_GEOMETRY_CUDA_SUCCESS;
        require(out && capacity>=60,CUGEO_GEOMETRY_CUDA_CAPACITY,"capability array capacity below required count");
        for (unsigned i=0;i<60;++i) {
            require(out[i].struct_size==sizeof(cugeo_geometry_cuda_capability),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"bulk capability records require exact structure size");
            descriptor(out+i); require(out[i].reserved0==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        }
        for (unsigned i=0;i<40;++i) {
            out[i].provider=p->provider; out[i].profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
            // Preserve the two original table entries, then append reverse
            // Intersects and both orientations of the four added predicates.
            const unsigned predicate=i>=20 ? (i-20)%10 : i<2 ? 0 : (i<11 ? i-1 : i-10);
            out[i].operation=predicate/2+1;
            out[i].left_geometry=predicate%2 ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
            out[i].right_geometry=predicate%2 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
            out[i].result_kind=i>=30 ? CUGEO_GEOMETRY_CUDA_RESULT_PAIRS : i>=20 ? CUGEO_GEOMETRY_CUDA_RESULT_SELECTION : (i==1 || i>=11) ? CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS : CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS;
            out[i].qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED; out[i].reserved0=0;
        }
        for (unsigned i=40;i<45;++i) {
            out[i].provider=p->provider; out[i].profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; out[i].operation=CUGEO_GEOMETRY_CUDA_DWITHIN;
            out[i].left_geometry=(i==42 || i==44) ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
            out[i].right_geometry=(i==41 || i==43) ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
            out[i].result_kind=i<43 ? CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS : CUGEO_GEOMETRY_CUDA_RESULT_PAIRS;
            out[i].qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED; out[i].reserved0=0;
        }
        // Point x Point Booleans of the five topology predicates: a Point
        // regions operand pairs as single-vertex rows.
        for (unsigned i=45;i<50;++i) {
            out[i].provider=p->provider; out[i].profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; out[i].operation=i-44;
            out[i].left_geometry=CUGEO_GEOMETRY_CUDA_POINT; out[i].right_geometry=CUGEO_GEOMETRY_CUDA_POINT;
            out[i].result_kind=CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS;
            out[i].qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED; out[i].reserved0=0;
        }
        for (unsigned i=50;i<52;++i) {
            out[i].provider=p->provider; out[i].profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
            out[i].operation=i==50 ? CUGEO_GEOMETRY_CUDA_INTERSECTS : CUGEO_GEOMETRY_CUDA_CONTAINS;
            out[i].left_geometry=CUGEO_GEOMETRY_CUDA_REGION; out[i].right_geometry=CUGEO_GEOMETRY_CUDA_REGION;
            out[i].result_kind=CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS;
            out[i].qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED; out[i].reserved0=0;
        }
        for (unsigned i=52;i<60;++i) {
            const auto pair=(i-52)/2;
            out[i].provider=p->provider; out[i].profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
            out[i].operation=CUGEO_GEOMETRY_CUDA_RELATE;
            out[i].left_geometry=pair/2 ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
            out[i].right_geometry=pair%2 ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
            out[i].result_kind=(i-52)%2 ? CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS : CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS;
            out[i].qualification=CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED; out[i].reserved0=0;
        }
        return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" const char* cugeo_geometry_cuda_contract_digest(void) { return CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST; }
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_context_create(const char* expected,const cugeo_geometry_cuda_context_options* o,cugeo_geometry_cuda_context** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    if (!expected || std::strncmp(expected,CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,sizeof(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST))!=0)
        return CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { descriptor(o); require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context output");
        const auto* p=select_provider(o->provider);
        require(o->flags==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown context flags");
        require(o->profile==CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported semantic profile");
        require(o->device_ordinal>=0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"device ordinal must be nonnegative");
        require(o->owned_device_bytes && o->host_output_bytes && o->output_rows && o->point_tile && o->work_per_launch,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"all budgets and execution extents must be nonzero");
        require(cugeo_geometry_cuda::fragments::edge_telemetry_work_is_bounded(o->work_per_launch),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "work per launch exceeds checked edge-telemetry aggregation bound");
        if (o->device_allocator) {
            descriptor(o->device_allocator);
            require(o->device_allocator->allocate && o->device_allocator->deallocate,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "a device allocator requires allocate and deallocate");
        }
        if (o->pinned_allocator) {
            descriptor(o->pinned_allocator);
            require(o->pinned_allocator->allocate && o->pinned_allocator->deallocate,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "a pinned allocator requires allocate and deallocate");
        }
        auto c=std::make_unique<cugeo_geometry_cuda_context>(); c->provider=p;
        const auto status=p->context_create(o,&c->state,d); if (status) return status;
        *out=c.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" void cugeo_geometry_cuda_context_retain(cugeo_geometry_cuda_context* c) { retain(c); }
extern "C" void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context* c) { release(c); }
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_context_get_memory_info(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_memory_info* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(c,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context"); descriptor(out);
        std::lock_guard<std::mutex> lock(c->mutex); return c->provider->memory_info(c->state,out,d); });
}
extern "C" void cugeo_geometry_cuda_geometry_retain(cugeo_geometry_cuda_geometry* p) { retain(p); }
extern "C" void cugeo_geometry_cuda_geometry_release(cugeo_geometry_cuda_geometry* p) { if (p) release_resource(p); }
extern "C" void cugeo_geometry_cuda_index_retain(cugeo_geometry_cuda_index* p) { retain(p); }
extern "C" void cugeo_geometry_cuda_index_release(cugeo_geometry_cuda_index* p) { if (p) release_resource(p); }
extern "C" void cugeo_geometry_cuda_result_retain(cugeo_geometry_cuda_result* p) { retain(p); }
extern "C" void cugeo_geometry_cuda_result_release(cugeo_geometry_cuda_result* p) { if (p) release_resource(p); }
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_upload(cugeo_geometry_cuda_context* c,const cugeo_geometry_cuda_geometry_desc* input,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(c && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context or geometry output"); descriptor(input);
        require(input->flags==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown geometry flags");
        require(input->kind==CUGEO_GEOMETRY_CUDA_POINT || input->kind==CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported geometry kind");
        auto g=std::make_unique<cugeo_geometry_cuda_geometry>(c,input->kind,input->rows);
        cugeo_geometry_cuda_status status; { std::lock_guard<std::mutex> lock(c->mutex); status=c->provider->geometry_upload(c->state,input,&g->state,d); }
        if (status) return status; *out=g.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_get_info(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* geometry,cugeo_geometry_cuda_geometry_info* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        same_owner(c,static_cast<Resource*>(geometry)); descriptor(out);
        if (!geometry->inspect_pending) not_pending(geometry);
        require(geometry->provider->geometry_info,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider geometry metadata unavailable");
        cugeo_geometry_cuda_geometry_info value=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
        cugeo_geometry_cuda_status status; { std::lock_guard<std::mutex> lock(c->mutex);
            status=geometry->provider->geometry_info(c->state,geometry->state,&value,d); }
        if (status) return status;
        geometry->operand_kind=cugeo_geometry_cuda_geometry_operand_kind(value.kind,value.family_mask);
        geometry->pending=false;
        validate_geometry_info(c,geometry,value);
        const auto size=out->struct_size; *out=value; out->struct_size=size; return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
namespace {
// Before either prepare entry allocates its index handle.
void check_group_keys(const cugeo_geometry_cuda_group_keys* keys,const cugeo_geometry_cuda_geometry* regions) {
    const auto checked=cugeo_geometry_cuda::group_keys::check(*keys,regions->rows);
    require(checked.status==CUGEO_GEOMETRY_CUDA_SUCCESS,checked.status,checked.message);
}
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* regions,const cugeo_geometry_cuda_group_keys* keys,cugeo_geometry_cuda_index** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { owner(c,regions); descriptor(keys); stats_init(stats); require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing index output");
        require(operation_kind(regions, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION || operation_kind(regions) == CUGEO_GEOMETRY_CUDA_POINT,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "index requires region or Point geometry");
        check_group_keys(keys,regions);
        auto index=std::make_unique<cugeo_geometry_cuda_index>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status; { std::lock_guard<std::mutex> lock(c->mutex); status=c->provider->index_prepare(c->state,regions->state,keys,&index->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=index.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare_selected(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* regions,cugeo_geometry_cuda_result* selection,const cugeo_geometry_cuda_group_keys* keys,cugeo_geometry_cuda_index** out,cugeo_geometry_cuda_selected_index_telemetry* telemetry,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        owner(c,regions); owner(c,selection); descriptor(keys); stats_init(stats);
        if (telemetry) output_descriptor(telemetry);
        require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing index output");
        require(operation_kind(regions, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION || operation_kind(regions) == CUGEO_GEOMETRY_CUDA_POINT,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "selected index requires region or Point geometry");
        require(c->provider->index_prepare_selected,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement selected region index preparation");
        check_group_keys(keys,regions);
        auto index=std::make_unique<cugeo_geometry_cuda_index>(c);
        cugeo_geometry_cuda_selected_index_telemetry t=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_selected_index_telemetry);
        cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status=c->provider->index_prepare_selected(c->state,regions->state,selection->state,keys,
                                                     &index->state,&t,&s,d); }
        stats_copy(stats,s);
        if (status) return status;
        if (telemetry) { const auto size=telemetry->struct_size; *telemetry=t; telemetry->struct_size=size; }
        *out=index.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairs(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,const cugeo_geometry_cuda_pairs_request* request,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { owner(c,points); owner(c,regions); descriptor(request); stats_init(stats);
        require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result output");
        require(request->flags==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown pair request flags");
        require(request->operation == CUGEO_GEOMETRY_CUDA_INTERSECTS && operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT &&
                    operation_kind(regions, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported operation/geometry tuple");
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status; { std::lock_guard<std::mutex> lock(c->mutex); status=c->provider->evaluate_pairs(c->state,points->state,regions->state,request,nullptr,&result->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_point_region(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,const cugeo_geometry_cuda_point_region_request* request,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { owner(c,points); owner(c,regions); descriptor(request); stats_init(stats);
        require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result output");
        require(request->operand_order<=CUGEO_GEOMETRY_CUDA_REGION_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported operand orientation");
        require(((request->operation >= CUGEO_GEOMETRY_CUDA_INTERSECTS && request->operation <= CUGEO_GEOMETRY_CUDA_COVERED_BY) ||
                 request->operation == CUGEO_GEOMETRY_CUDA_TOUCHES) &&
                    operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT &&
                    (operation_kind(regions, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION || operation_kind(regions) == CUGEO_GEOMETRY_CUDA_POINT),
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported operation/geometry tuple");
        require(c->provider->evaluate_point_region,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider does not implement point-region predicates");
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status; { std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->evaluate_point_region(c->state,points->state,regions->state,request,&result->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_filter_literal_region_intersects(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* literal,cugeo_geometry_cuda_geometry* rows,const cugeo_geometry_cuda_literal_region_intersects_request* request,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        owner(c,literal); owner(c,rows); descriptor(request); stats_init(stats);
        require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result output");
        require(!request->flags && !request->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown region filter flags or reserved field");
        require(operation_kind(literal, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION && operation_kind(rows, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "literal region Intersects requires two region geometries");
        require(request->literal_row<literal->rows,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"literal row outside geometry extent");
        require(request->first_row<=rows->rows && request->row_count<=rows->rows-request->first_row,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"region filter range outside geometry extent");
        require(c->provider->filter_literal_region_intersects,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement literal region Intersects");
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_status status; { std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->filter_literal_region_intersects(c->state,literal->state,rows->state,request,&result->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
// Shared descriptor contract of the scalar-region count and mask entries
// (after descriptor_header: reserved[0] may carry the DWithin radius).
static void scalar_region_request(const cugeo_geometry_cuda_scalar_region_point_count_request* request,
                                  const cugeo_geometry_cuda_geometry* points,const cugeo_geometry_cuda_geometry* regions) {
    const bool dwithin=request->operation==CUGEO_GEOMETRY_CUDA_DWITHIN;
    const uint32_t radius_flags=CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS|CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS;
    require(!(request->flags & ~radius_flags) && !request->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "unknown scalar-region flags or reserved field");
    require(dwithin ? request->flags==CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS || request->flags==CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS
                    : request->flags==0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"scalar-region DWithin needs exactly one radius flag; topology takes none");
    for (size_t i=0;i<4;++i)
        require(request->reserved[i]==0 || (i==0 && request->flags==CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
    require(request->operand_order<=CUGEO_GEOMETRY_CUDA_REGION_POINT,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported operand orientation");
    require(((request->operation >= CUGEO_GEOMETRY_CUDA_INTERSECTS && request->operation <= CUGEO_GEOMETRY_CUDA_COVERED_BY) ||
             request->operation == CUGEO_GEOMETRY_CUDA_TOUCHES || dwithin) &&
                operation_kind(points) == CUGEO_GEOMETRY_CUDA_POINT && operation_kind(regions, CUGEO_GEOMETRY_CUDA_REGION) == CUGEO_GEOMETRY_CUDA_REGION,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "unsupported operation/geometry tuple");
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_count_scalar_region_points(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,const cugeo_geometry_cuda_scalar_region_point_count_request* request,uint64_t* count,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (count) *count=0;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        owner(c,points); owner(c,regions); descriptor_header(request); stats_init(stats);
        require(count,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing count output");
        scalar_region_request(request,points,regions);
        require(request->region_row<regions->rows,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"scalar region row outside geometry extent");
        require(request->first_point<=points->rows && request->point_count<=points->rows-request->first_point,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"point range outside geometry extent");
        require(c->provider->count_scalar_region_points,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement scalar-region Point count");
        uint64_t value=0; cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->count_scalar_region_points(c->state,points->state,regions->state,request,&value,&s,d); }
        stats_copy(stats,s); if (status) return status; *count=value; return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_scalar_region_points(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,const cugeo_geometry_cuda_scalar_region_point_count_request* request,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        owner(c,points); owner(c,regions); descriptor_header(request); result_metadata(stats,out);
        scalar_region_request(request,points,regions);
        require(request->region_row<regions->rows,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"scalar region row outside geometry extent");
        require(request->first_point<=points->rows && request->point_count<=points->rows-request->first_point,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"point range outside geometry extent");
        require(c->provider->evaluate_scalar_region_points,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,
                "provider does not implement scalar-region Point evaluation");
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->evaluate_scalar_region_points(c->state,points->state,regions->state,request,&result->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_get_info(cugeo_geometry_cuda_result* r,cugeo_geometry_cuda_result_info* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(r,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result"); descriptor(out); std::lock_guard<std::mutex> lock(r->owner->mutex);
        return r->provider->result_info(r->owner->state,r->state,out,d); });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairing(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,const cugeo_geometry_cuda_pairing_request* request,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        pairing_metadata(c,points,regions,request); result_metadata(stats,out);
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->evaluate_pairing(c->state,points->state,regions->state,request,&result->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairing_device(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_geometry* regions,const cugeo_geometry_cuda_cuda_pairing_desc* request,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        pairing_tuple(c,points,regions,request); result_metadata(stats,out);
        require(!request->reserved0 && !request->reserved1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        require(c->provider->evaluate_pairing_device,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider does not implement device pair maps");
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->evaluate_pairing_device(c->state,points->state,regions->state,request,&result->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_index_get_info(cugeo_geometry_cuda_index* index,cugeo_geometry_cuda_index_info* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(index,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing index"); output_descriptor(out);
        require(!out->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        require(index->provider->index_info,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider index metadata unavailable");
        std::lock_guard<std::mutex> lock(index->owner->mutex); return index->provider->index_info(index->owner->state,index->state,out,d); });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_execute_prepared(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_index* index,const cugeo_geometry_cuda_prepared_request* request,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        prepared_metadata(c,points,index,request); result_metadata(stats,out);
        auto result=std::make_unique<cugeo_geometry_cuda_result>(c); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
            status=c->provider->execute_prepared(c->state,points->state,index->state,request,nullptr,&result->state,&s,d); }
        stats_copy(stats,s); if (status) return status; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
namespace {
cugeo_geometry_cuda_status copy(cugeo_geometry_cuda_result* r,uint32_t kind,void* values,uint8_t* validity,void* counts,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(r,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result"); std::lock_guard<std::mutex> lock(r->owner->mutex);
        return r->provider->result_copy(r->owner->state,r->state,kind,values,validity,counts,capacity,d); });
}
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_relations_host(cugeo_geometry_cuda_result* r,uint8_t* values,uint8_t* validity,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return copy(r,CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS,values,validity,nullptr,capacity,d);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_booleans_host(cugeo_geometry_cuda_result* r,uint8_t* values,uint8_t* validity,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return copy(r,CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS,values,validity,nullptr,capacity,d);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_selection_host(cugeo_geometry_cuda_result* r,uint64_t* rows,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return copy(r,CUGEO_GEOMETRY_CUDA_RESULT_SELECTION,rows,nullptr,nullptr,capacity,d);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_pairs_host(cugeo_geometry_cuda_result* r,uint64_t* left,uint64_t* right,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return copy(r,CUGEO_GEOMETRY_CUDA_RESULT_PAIRS,left,nullptr,right,capacity,d);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_metrics_host(cugeo_geometry_cuda_result* r,uint64_t* rows,double* distances,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return copy(r,CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS,rows,nullptr,distances,capacity,d);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_pair_metrics_host(cugeo_geometry_cuda_result* r,uint64_t* rows,double* distances,uint8_t* validity,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return copy(r,CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS,rows,validity,distances,capacity,d);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_coordinates_host(cugeo_geometry_cuda_result* r,double* x,double* y,uint8_t* validity,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return copy(r,CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES,x,validity,y,capacity,d);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_counts_host(cugeo_geometry_cuda_result* r,int64_t* keys,uint8_t* validity,int64_t* counts,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) {
    return copy(r,CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS,keys,validity,counts,capacity,d);
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_context_cuda_identity(cugeo_geometry_cuda_context* c,CUcontext* out,int32_t* ordinal,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(c && out && ordinal,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing CUDA identity output"); std::lock_guard<std::mutex> lock(c->mutex);
        void* context=nullptr; const auto status=c->provider->context_identity(c->state,&context,ordinal,d);
        if (!status) *out=reinterpret_cast<CUcontext>(context); return status; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_wkb_device(cugeo_geometry_cuda_context* c,const cugeo_geometry_cuda_cuda_wkb_column_desc* input,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(c && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context or geometry output"); descriptor(input); stats_init(stats);
        // The report is cleared before any other check, so every failure
        // below leaves it zeroed rather than stale.
        if (auto* report=input->report) {
            output_descriptor(report);
            const auto size=report->struct_size;
            *report=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);report->struct_size=size;
        }
        require(!(input->flags&~uint32_t(CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64|CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY|CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID|CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX|CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED|CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID)) && !input->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown WKB column flags or reserved field");
        wkb_srid_flags(input->flags, input->identity.srid_mode);
        require(input->kind==CUGEO_GEOMETRY_CUDA_POINT || input->kind==CUGEO_GEOMETRY_CUDA_REGION || input->kind==CUGEO_GEOMETRY_CUDA_ANY,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported WKB geometry kind");
        require(input->validity_encoding==CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID ||
                input->validity_encoding==CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unsupported WKB validity encoding");
        require(c->provider->geometry_decode_wkb,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider WKB decode unavailable");
        auto geometry=std::make_unique<cugeo_geometry_cuda_geometry>(c,input->kind,input->rows);
        cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status=c->provider->geometry_decode_wkb(c->state,input,&geometry->state,&s,d);
          if (!status) {
              // The provider chose the layout or WKB storage (CUGEO_GEOMETRY_CUDA_ANY) and
              // reports the decoded families; the handle carries the kind and
              // the executable gate GeoArrow import sets for normalized layouts.
              cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
              status=c->provider->geometry_info(c->state,geometry->state,&info,d);
              if (!status) {
                  geometry->geometry_kind=info.kind;
                  geometry->operand_kind=cugeo_geometry_cuda_geometry_operand_kind(info.kind,info.family_mask);
                  geometry->executable=info.kind==CUGEO_GEOMETRY_CUDA_WKB ||
                      !(info.family_mask&(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
              }
          } }
        stats_copy(stats,s); if (status) return status; *out=geometry.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_wkb_host(cugeo_geometry_cuda_context* c,const cugeo_geometry_cuda_wkb_host_column_desc* input,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(c && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context or geometry output"); descriptor(input); stats_init(stats);
        if (auto* report=input->report) {
            output_descriptor(report);
            const auto size=report->struct_size;
            *report=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);report->struct_size=size;
        }
        require(!(input->flags&~uint32_t(CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64|CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY|CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID|CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID|CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED|CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID)) && !input->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown WKB column flags or reserved field");
        wkb_srid_flags(input->flags, input->identity.srid_mode);
        require(input->kind==CUGEO_GEOMETRY_CUDA_POINT || input->kind==CUGEO_GEOMETRY_CUDA_REGION || input->kind==CUGEO_GEOMETRY_CUDA_ANY,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported WKB geometry kind");
        require(input->validity_encoding==CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID ||
                input->validity_encoding==CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unsupported WKB validity encoding");
        // Host spans are only copied, so the checks the device decoder cannot
        // repeat on staging (presence against extent, width alignment) are
        // made here. Extents themselves are rechecked by the decoder.
        const uint64_t width=(input->flags&CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64) ? 8 : 4;
        require(input->rows<(uint64_t(1)<<56) && input->offsets_bytes==(input->rows+1)*width,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB offsets span/extent mismatch");
        require(input->offsets && reinterpret_cast<uintptr_t>(input->offsets)%width==0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing or misaligned WKB offsets");
        require(!input->payload_bytes || input->payload,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing WKB payload");
        if (input->validity_encoding==CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID)
            require(!input->validity && !input->validity_bytes && !input->validity_bit_offset,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"all-valid WKB column has bitmap state");
        else
            require(!input->validity_bytes || input->validity,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing WKB validity bitmap");
        require(input->row_status ? input->row_status_bytes==input->rows : !input->row_status_bytes,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB row status span/extent mismatch");
        require(input->row_srid ? input->row_srid_bytes==input->rows*4 &&
                    reinterpret_cast<uintptr_t>(input->row_srid)%4==0 : !input->row_srid_bytes,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB row SRID span/extent mismatch or misaligned");
        require(c->provider->geometry_decode_wkb_host && c->provider->geometry_info,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider host WKB decode unavailable");
        auto geometry=std::make_unique<cugeo_geometry_cuda_geometry>(c,input->kind,input->rows);
        cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status=c->provider->geometry_decode_wkb_host(c->state,input,&geometry->state,&s,d);
          if (!status) {
              cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
              status=c->provider->geometry_info(c->state,geometry->state,&info,d);
              if (!status) {
                  geometry->geometry_kind=info.kind;
                  geometry->operand_kind=cugeo_geometry_cuda_geometry_operand_kind(info.kind,info.family_mask);
                  geometry->executable=info.kind==CUGEO_GEOMETRY_CUDA_WKB ||
                      !(info.family_mask&(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
              }
          } }
        stats_copy(stats,s); if (status) return status; *out=geometry.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_import_arrow_device(cugeo_geometry_cuda_context* c,const cugeo_geometry_cuda_cuda_geoarrow_desc* input,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(c && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context or geometry output"); descriptor(input); stats_init(stats);
        require(!input->flags,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown GeoArrow import flags");
        require(input->schema && input->array,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing ArrowSchema or ArrowDeviceArray");
        require(input->kind==CUGEO_GEOMETRY_CUDA_POINT || input->kind==CUGEO_GEOMETRY_CUDA_REGION || input->kind==CUGEO_GEOMETRY_CUDA_ANY,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported GeoArrow geometry kind");
        require(c->provider->geometry_import_arrow,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider GeoArrow import unavailable");
        auto geometry=std::make_unique<cugeo_geometry_cuda_geometry>(c,input->kind,0);
        cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status=c->provider->geometry_import_arrow(c->state,input,&geometry->state,&s,d);
          if (!status) {
              // The provider chose the layout from the extension type.
              cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
              status=c->provider->geometry_info(c->state,geometry->state,&info,d);
              if (!status) {
                  geometry->geometry_kind=info.kind; geometry->rows=info.rows;
                  geometry->executable=!(info.family_mask&(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
                  geometry->pending=input->stream!=nullptr;
              }
          } }
        stats_copy(stats,s); if (status) return status; *out=geometry.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_shapefile_device(cugeo_geometry_cuda_context* c,const cugeo_geometry_cuda_cuda_shapefile_desc* input,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(c && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context or geometry output"); descriptor(input); stats_init(stats);
        require(!(input->flags&~uint32_t(CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED)) && !input->reserved1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "unknown Shapefile decode flags or reserved field");
        require(input->kind==CUGEO_GEOMETRY_CUDA_POINT || input->kind==CUGEO_GEOMETRY_CUDA_REGION || input->kind==CUGEO_GEOMETRY_CUDA_ANY,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported Shapefile geometry kind");
        require(c->provider->geometry_decode_shapefile,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider Shapefile decode unavailable");
        auto geometry=std::make_unique<cugeo_geometry_cuda_geometry>(c,input->kind,0);
        cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status=c->provider->geometry_decode_shapefile(c->state,input,&geometry->state,&s,d);
          if (!status) {
              // The provider chose the layout from the file's shape type.
              cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
              status=c->provider->geometry_info(c->state,geometry->state,&info,d);
              if (!status) {
                  geometry->geometry_kind=info.kind; geometry->rows=info.rows;
                  geometry->executable=!(info.family_mask&(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
              }
          } }
        stats_copy(stats,s); if (status) return status; *out=geometry.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_flatgeobuf_device(cugeo_geometry_cuda_context* c,const cugeo_geometry_cuda_cuda_flatgeobuf_desc* input,cugeo_geometry_cuda_geometry** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(c && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing context or geometry output"); descriptor(input); stats_init(stats);
        require(!(input->flags&~uint32_t(CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED)) && !input->reserved0 && !input->reserved1,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown FlatGeobuf decode flags or reserved field");
        for (auto word:input->reserved) require(!word,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero FlatGeobuf decode reserved word");
        require(input->kind==CUGEO_GEOMETRY_CUDA_POINT || input->kind==CUGEO_GEOMETRY_CUDA_REGION || input->kind==CUGEO_GEOMETRY_CUDA_ANY,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported FlatGeobuf geometry kind");
        require(c->provider->geometry_decode_flatgeobuf,CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider FlatGeobuf decode unavailable");
        auto geometry=std::make_unique<cugeo_geometry_cuda_geometry>(c,input->kind,0);
        cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status=c->provider->geometry_decode_flatgeobuf(c->state,input,&geometry->state,&s,d);
          if (!status) {
              // The provider chose the layout from the header and the rows.
              cugeo_geometry_cuda_geometry_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
              status=c->provider->geometry_info(c->state,geometry->state,&info,d);
              if (!status) {
                  geometry->geometry_kind=info.kind; geometry->rows=info.rows;
                  geometry->executable=!(info.family_mask&(CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
              }
          } }
        stats_copy(stats,s); if (status) return status; *out=geometry.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_borrow_row_states_device(cugeo_geometry_cuda_geometry* geometry,CUstream consumer,cugeo_geometry_cuda_cuda_geometry_row_state_view* view,cugeo_geometry_cuda_device_lease** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(geometry && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing geometry or lease output"); descriptor(view);
        not_pending(geometry);
        require(!view->reserved0 && !view->reserved1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        require(consumer && consumer!=CU_STREAM_LEGACY && consumer!=CU_STREAM_PER_THREAD,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"an explicit nondefault stream is required");
        require(geometry->provider->geometry_row_states_view && geometry->provider->geometry_row_states_acquire,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider geometry row states unavailable");
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(geometry);
        cugeo_geometry_cuda_cuda_geometry_row_state_view internal=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
        cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(geometry->owner->mutex);
          void* expected_context=nullptr; int32_t expected_device=-1;
          status=geometry->provider->context_identity(geometry->owner->state,&expected_context,&expected_device,d);
          if (!status) {
              status=geometry->provider->geometry_row_states_view(geometry->owner->state,geometry->state,&internal,d);
          }
          if (!status) {
              require(internal.struct_size==sizeof(internal),
                      CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state ABI");
              require(internal.provider==geometry->provider->provider,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state authority");
              require(internal.kind==geometry->geometry_kind,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state kind");
              require(internal.encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state encoding");
              require(internal.length==geometry->rows && internal.bytes==geometry->rows,
                      CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state extent");
              require((internal.length==0) == (internal.states==nullptr),CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state pointer");
              require(internal.cuda_context==expected_context && internal.device_ordinal==expected_device,
                      CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state context/device");
              require(!internal.reserved0 && !internal.reserved1,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state reserved field");
              for (auto word:internal.reserved) require(!word,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry row-state reserved field");
              status=lease->borrow([&](void** private_lease) { return geometry->provider->geometry_row_states_acquire(geometry->owner->state,geometry->state,consumer,private_lease,d); });
          } }
        if (status) return status;
        const auto size=view->struct_size; *view=internal; view->struct_size=size;
        *out=lease.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_borrow_storage_device(cugeo_geometry_cuda_geometry* geometry,CUstream consumer,cugeo_geometry_cuda_cuda_geometry_desc* view,cugeo_geometry_cuda_device_lease** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(geometry && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing geometry or lease output"); descriptor(view);
        not_pending(geometry);
        require(consumer && consumer!=CU_STREAM_LEGACY && consumer!=CU_STREAM_PER_THREAD,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"an explicit nondefault stream is required");
        require(geometry->provider->geometry_storage_view && geometry->provider->geometry_row_states_acquire,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,"provider geometry storage unavailable");
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(geometry);
        cugeo_geometry_cuda_cuda_geometry_desc internal=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
        internal.geometry=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
        cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(geometry->owner->mutex);
          void* expected_context=nullptr; int32_t expected_device=-1;
          status=geometry->provider->context_identity(geometry->owner->state,&expected_context,&expected_device,d);
          if (!status) status=geometry->provider->geometry_storage_view(geometry->owner->state,geometry->state,&internal,d);
          if (!status) {
              require(internal.geometry.kind==geometry->geometry_kind && internal.geometry.rows==geometry->rows,
                      CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry storage kind/extent");
              require(internal.cuda_context==expected_context && internal.device_ordinal==expected_device,
                      CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider geometry storage context/device");
              status=lease->borrow([&](void** private_lease) { return geometry->provider->geometry_row_states_acquire(geometry->owner->state,geometry->state,consumer,private_lease,d); });
          } }
        if (status) return status;
        const auto size=view->struct_size; *view=internal; view->struct_size=size;
        *out=lease.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_device(cugeo_geometry_cuda_result* r,CUstream consumer,cugeo_geometry_cuda_cuda_result_view* view,cugeo_geometry_cuda_device_lease** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(r && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result or lease output"); descriptor(view);
        require(view->reserved0==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(r); cugeo_geometry_cuda_status status;
        cugeo_geometry_cuda_cuda_result_view internal=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);
        { std::lock_guard<std::mutex> lock(r->owner->mutex);
          cugeo_geometry_cuda_result_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info); status=r->provider->result_info(r->owner->state,r->state,&info,d);
          if (!status) { require(info.kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS || info.kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS || info.kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"result kind requires its typed device lease");
              status=lease->borrow([&](void** private_lease) { return r->provider->result_borrow(r->owner->state,r->state,consumer,&internal,private_lease,d); }); } }
        if (status) return status;
        const auto size=view->struct_size; *view=internal; view->struct_size=size;
        *out=lease.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_rows_device(cugeo_geometry_cuda_result* r,CUstream consumer,cugeo_geometry_cuda_cuda_row_result_view* view,cugeo_geometry_cuda_device_lease** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(r && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result or lease output"); descriptor(view);
        require(!view->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(r); cugeo_geometry_cuda_status status;
        cugeo_geometry_cuda_cuda_result_view internal=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);
        { std::lock_guard<std::mutex> lock(r->owner->mutex);
          cugeo_geometry_cuda_result_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info); status=r->provider->result_info(r->owner->state,r->state,&info,d);
          if (!status) { require(info.kind==CUGEO_GEOMETRY_CUDA_RESULT_SELECTION || info.kind==CUGEO_GEOMETRY_CUDA_RESULT_PAIRS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"result does not contain row IDs");
              status=lease->borrow([&](void** private_lease) { return r->provider->result_borrow(r->owner->state,r->state,consumer,&internal,private_lease,d); }); } }
        if (status) return status;
        view->kind=internal.kind; view->provider=internal.provider; view->capacity=internal.capacity; view->length=internal.length;
        view->left_rows=static_cast<const uint64_t*>(internal.values); view->right_rows=reinterpret_cast<const uint64_t*>(internal.counts);
        view->cuda_context=internal.cuda_context; view->device_ordinal=internal.device_ordinal; *out=lease.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_metrics_device(cugeo_geometry_cuda_result* r,CUstream consumer,cugeo_geometry_cuda_cuda_point_metric_result_view* view,cugeo_geometry_cuda_device_lease** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(r && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result or lease output"); descriptor(view);
        require(!view->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(r); cugeo_geometry_cuda_status status;
        cugeo_geometry_cuda_cuda_result_view internal=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);
        { std::lock_guard<std::mutex> lock(r->owner->mutex);
          cugeo_geometry_cuda_result_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info); status=r->provider->result_info(r->owner->state,r->state,&info,d);
          if (!status) { require(info.kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"result does not contain point metrics");
              status=lease->borrow([&](void** private_lease) { return r->provider->result_borrow(r->owner->state,r->state,consumer,&internal,private_lease,d); }); } }
        if (status) return status;
        view->kind=internal.kind; view->provider=internal.provider; view->capacity=internal.capacity; view->length=internal.length;
        view->source_rows=static_cast<const uint64_t*>(internal.values); view->distances=reinterpret_cast<const double*>(internal.counts);
        view->cuda_context=internal.cuda_context; view->device_ordinal=internal.device_ordinal; *out=lease.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_pair_metrics_device(cugeo_geometry_cuda_result* r,CUstream consumer,cugeo_geometry_cuda_cuda_point_pair_metric_result_view* view,cugeo_geometry_cuda_device_lease** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(r && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result or lease output"); descriptor(view);
        require(!view->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(r); cugeo_geometry_cuda_status status;
        cugeo_geometry_cuda_cuda_result_view internal=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);
        { std::lock_guard<std::mutex> lock(r->owner->mutex);
          cugeo_geometry_cuda_result_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info); status=r->provider->result_info(r->owner->state,r->state,&info,d);
          if (!status) { require(info.kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"result does not contain aligned point-pair metrics");
              status=lease->borrow([&](void** private_lease) { return r->provider->result_borrow(r->owner->state,r->state,consumer,&internal,private_lease,d); }); } }
        if (status) return status;
        view->kind=internal.kind; view->provider=internal.provider; view->capacity=internal.capacity; view->length=internal.length;
        view->source_rows=static_cast<const uint64_t*>(internal.values); view->distances=reinterpret_cast<const double*>(internal.counts);
        view->validity=internal.validity; view->cuda_context=internal.cuda_context; view->device_ordinal=internal.device_ordinal;
        *out=lease.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_coordinates_device(cugeo_geometry_cuda_result* r,CUstream consumer,cugeo_geometry_cuda_cuda_point_coordinate_result_view* view,cugeo_geometry_cuda_device_lease** out,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { require(r && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing result or lease output"); descriptor(view);
        require(!view->reserved0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonzero reserved field");
        auto lease=std::make_unique<cugeo_geometry_cuda_device_lease>(r); cugeo_geometry_cuda_status status;
        cugeo_geometry_cuda_cuda_result_view internal=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);
        { std::lock_guard<std::mutex> lock(r->owner->mutex);
          cugeo_geometry_cuda_result_info info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info); status=r->provider->result_info(r->owner->state,r->state,&info,d);
          if (!status) { require(info.kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"result does not contain point coordinates");
              status=lease->borrow([&](void** private_lease) { return r->provider->result_borrow(r->owner->state,r->state,consumer,&internal,private_lease,d); }); } }
        if (status) return status;
        view->kind=internal.kind; view->provider=internal.provider; view->capacity=internal.capacity; view->length=internal.length;
        view->x=static_cast<const double*>(internal.values); view->y=reinterpret_cast<const double*>(internal.counts); view->validity=internal.validity;
        view->cuda_context=internal.cuda_context; view->device_ordinal=internal.device_ordinal; *out=lease.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_device_lease_release(cugeo_geometry_cuda_device_lease* lease,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status { if (!lease) return CUGEO_GEOMETRY_CUDA_SUCCESS;
        cugeo_geometry_cuda_status status; { std::lock_guard<std::mutex> lock(lease->resource->owner->mutex);
            status=lease->provider->lease_release(lease->resource->owner->state,lease->state,d); }
        if (!status) delete lease; return status; });
}
