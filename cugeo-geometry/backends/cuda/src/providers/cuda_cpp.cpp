// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../runtime/runtime.h"
#include "provider.h"
#include "cuda_cpp_internal.hpp"
#include "group_keys.hpp"
#include "point_windows.hpp"
#include "../device/point_region.h"
#include "../fragments/prepared_view.h"
#include "../geometry/region_layout.h"
#include "../io/geometry_export.h"
#include "../io/wkb_decode.h"
#include "../io/wkb_hex.h"
#include "../preparation/device_input.h"
#include <cuda.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <vector>

extern "C" int cugeo_geometry_cuda_cpp_validation_ready();
extern "C" uint64_t cugeo_geometry_cuda_cpp_prepared_group_count(const cugeo_geometry_cuda_rt_query_session*);
namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_rt_identity identity(const cugeo_geometry_cuda_geometry_identity& x) { return {x.hi,x.lo,x.assurance_hi,x.assurance_lo,x.assurance,x.srid,x.srid_mode}; }
void assurance(const cugeo_geometry_cuda_geometry_identity& x) {
    require(x.srid_mode<=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE &&
                (x.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM || x.srid==0),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid SRID label mode or uniform label beside per-value labels");
    require(x.assurance<=CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid assurance tag");
    require(x.assurance!=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID || (x.hi==x.assurance_hi && x.lo==x.assurance_lo),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"VALID assurance is bound to another geometry version");
}
void span(const void* pointer,uint64_t actual,uint64_t expected,uint64_t alignment) {
    require(actual==expected,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"geometry span byte length does not match extent");
    require(!expected || pointer,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing geometry span");
    require(!pointer || reinterpret_cast<uintptr_t>(pointer)%alignment==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned geometry span");
}
void metadata(const cugeo_geometry_cuda_geometry_desc& d) {
    assurance(d.identity);
    span(d.row_srid,d.row_srid_bytes,
         d.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? mul(d.rows,4) : 0,4);
    if (d.kind == CUGEO_GEOMETRY_CUDA_WKB) {
        require(!d.coordinate_stride_bytes && !d.coordinates && !d.coordinates_bytes && !d.row_parts &&
                    !d.row_parts_bytes && !d.part_rings && !d.part_rings_bytes && !d.ring_coordinates &&
                    !d.ring_coordinates_bytes,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "WKB descriptor has normalized spans");
        span(d.wkb_offsets, d.wkb_offsets_bytes, mul(add(d.rows, 1), 8), 8);
        span(d.wkb_payload, d.wkb_payload_bytes, d.wkb_payload_bytes, 1);
        span(d.wkb_nan_points, d.wkb_nan_points_bytes, d.wkb_nan_points_bytes, 8);
        span(d.states, d.states_bytes, d.rows, 1);
        span(d.dimensions, d.dimensions_bytes, d.rows, 1);
        span(d.families, d.families_bytes, d.rows, 1);
        require(d.wkb_payload_bytes <= uint64_t(INT64_MAX), CUGEO_GEOMETRY_CUDA_CAPACITY, "WKB payload exceeds Int64");
        require(d.wkb_nan_points_bytes % 8 == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "WKB Point claims extent");
        return;
    }
    require(!d.wkb_offsets && !d.wkb_payload && !d.wkb_nan_points && !d.wkb_offsets_bytes &&
                !d.wkb_payload_bytes && !d.wkb_nan_points_bytes,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "normalized geometry has WKB spans");
    require(d.coordinate_stride_bytes==32,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"only four-slot binary64 coordinate stride is supported");
    require(d.rows<=INT64_MAX && d.parts<=INT64_MAX && d.rings<=INT64_MAX && d.vertices<=INT64_MAX,CUGEO_GEOMETRY_CUDA_CAPACITY,"geometry extent exceeds signed index domain");
    span(d.coordinates,d.coordinates_bytes,mul(d.vertices,32),8);
    span(d.states,d.states_bytes,d.rows,1); span(d.dimensions,d.dimensions_bytes,d.rows,1);
    if (d.kind==CUGEO_GEOMETRY_CUDA_POINT) {
        require(d.vertices==d.rows && !d.parts && !d.rings,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"point extent mismatch");
        require(!d.families && !d.row_parts && !d.part_rings && !d.ring_coordinates && !d.families_bytes && !d.row_parts_bytes && !d.part_rings_bytes && !d.ring_coordinates_bytes,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"point descriptor has region buffers");
        return;
    }
    span(d.families,d.families_bytes,d.rows,1);
    span(d.row_parts,d.row_parts_bytes,mul(add(d.rows,1),8),8);
    span(d.part_rings,d.part_rings_bytes,mul(add(d.parts,1),8),8);
    span(d.ring_coordinates,d.ring_coordinates_bytes,mul(add(d.rings,1),8),8);
}
void validate(const cugeo_geometry_cuda_geometry_desc& d) {
    metadata(d);
    if (d.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE)
        for (uint64_t row=0;row<d.rows;++row)
            require(d.states[row]==CUGEO_GEOMETRY_CUDA_NULL || (d.row_srid[row]>=0 && d.row_srid[row]<=999999),
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"geometry row has a non-normalized SRID label");
    if (d.kind==CUGEO_GEOMETRY_CUDA_POINT) {
        for (uint64_t row=0;row<d.rows;++row)
            require(geometry::point_row(d.states,d.dimensions,row),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "invalid point state or dimension");
        return;
    }
    const auto g=geometry::column_of(d);
    for (uint64_t i=0;i<=std::max({d.rows,d.parts,d.rings});++i)
        require(geometry::region_offsets(g,i),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nonmonotone/out-of-range offset");
    for (uint64_t row=0;row<d.rows;++row)
        require(geometry::region_row(g,4,row,geometry::upload_families),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "region row state, dimension, family, parts, sequences or ring closure do not match the layout");
    for (uint64_t vertex=0;vertex<d.vertices;++vertex)
        require(geometry::finite_xy(d.coordinates,4,vertex),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"non-finite region XY");
}
uint64_t empty_parts(const cugeo_geometry_cuda_geometry_desc& d) {
    return d.kind==CUGEO_GEOMETRY_CUDA_POINT ? 0 : geometry::ringless_parts(d.part_rings,0,d.parts);
}
uint32_t axes_mask(const cugeo_geometry_cuda_geometry_desc& d) {
    uint32_t result=0;
    for (uint64_t row=0;row<d.rows;++row) result|=uint32_t{1} << d.dimensions[row];
    return result;
}
uint32_t family_bit(const cugeo_geometry_cuda_geometry_desc& d,uint64_t row) {
    if (d.kind==CUGEO_GEOMETRY_CUDA_POINT) return CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
    const auto family=d.families[row];
    return family==1 ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT : family==2 ? CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING :
           family==3 ? CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON : CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
}
uint32_t family_mask(const cugeo_geometry_cuda_geometry_desc& d) {
    if (d.kind==CUGEO_GEOMETRY_CUDA_POINT) return CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
    uint32_t result=0;
    for (uint64_t row=0;row<d.rows;++row) result|=family_bit(d,row);
    return result;
}
// The families and dimensions of the descriptor's rows that are not NULL,
// and the dimensions of those that are Points.
void present_masks(const cugeo_geometry_cuda_geometry_desc& d,uint32_t& families,uint32_t& axes,uint32_t& point_axes) {
    families=0; axes=0; point_axes=0;
    for (uint64_t row=0;row<d.rows;++row) {
        if (d.states[row]==CUGEO_GEOMETRY_CUDA_NULL) continue;
        const auto family=family_bit(d,row),axis=uint32_t{1} << d.dimensions[row];
        families|=family; axes|=axis;
        if (family==CUGEO_GEOMETRY_CUDA_FAMILY_POINT) point_axes|=axis;
    }
}
// Adds reported runtime activity to this call's preparation/conversion work.
// Physical pin footprints can overlap and are not additive commitments.
void statistics(Context* c,const cugeo_geometry_cuda_rt_query_stats& s,uint64_t d2d,cugeo_geometry_cuda_stats* out,bool preparing) {
    c->owned_peak=std::max(c->owned_peak,add(c->owned,add(s.scratch_bytes,preparing ? s.retained_bytes : 0)));
    if (!out->runtime_baseline)
        out->runtime_baseline = s.runtime_baseline;
    out->retained_bytes = s.retained_bytes;
    out->scratch_bytes = std::max(out->scratch_bytes, s.scratch_bytes);
    out->planned_peak = std::max(out->planned_peak, s.planned_peak);
    out->observed_peak = std::max(out->observed_peak, s.observed_peak);
    out->h2d_bytes = add(out->h2d_bytes, s.h2d_bytes);
    out->d2h_bytes = add(out->d2h_bytes, s.d2h_bytes);
    out->d2d_bytes = add(out->d2d_bytes, d2d);
    out->scalar_reads = add(out->scalar_reads, s.scalar_reads);
    out->kernel_launches = add(out->kernel_launches, s.launches);
    uint64_t calls = 0, scratch = 0;
    cugeo_geometry_cuda_cpp_primitive_telemetry(&calls, &scratch);
    out->primitive_calls = add(out->primitive_calls, calls);
    out->primitive_scratch_bytes = std::max(out->primitive_scratch_bytes, scratch);
    out->candidate_pairs=s.candidate_pairs; out->matched_pairs=s.matched_pairs;
    out->output_count=s.output_count; out->reused_index=s.reused_index; out->context_owned_device_bytes=c->owned;
}
std::unique_ptr<Result> make_result(Context* c,uint32_t kind,uint64_t capacity) {
    require(capacity<=c->options.output_rows,CUGEO_GEOMETRY_CUDA_CAPACITY,"result capacity exceeds output row budget");
    const auto host_bytes=mul(capacity,kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS ? 2 : kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS ? 10 :
        kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS ? 24 :
        kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND ? 16 :
        kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS ? 9 :
        kind==CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS ? 43 :
        (kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS || kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES ||
         kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS) ? 17 :
        kind==CUGEO_GEOMETRY_CUDA_RESULT_SELECTION ? 8 : 16);
    // Results stay on the device. host_bytes reports the size of a host export,
    // whose destination the caller owns, so it is not charged to the host budget.
    auto r=std::make_unique<Result>(c); r->kind=kind; r->capacity=capacity; r->host_bytes=host_bytes;
    if (kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS ||
        kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND) {
        Layout layout;
        const auto query_rows=layout.slot(mul(capacity,8));
        const auto target_rows=kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS
            ? layout.slot(mul(capacity,8)) : 0;
        const auto distances=layout.slot(mul(capacity,8));
        const auto count=layout.slot(8);
        r->buffer=std::make_unique<Buffer>(c,layout.bytes);
        r->values=at<uint64_t>(*r->buffer,query_rows);
        r->right_rows=target_rows
            ? at<uint64_t>(*r->buffer,target_rows) : nullptr;
        r->distance=at<double>(*r->buffer,distances);
        r->device_count=at<uint64_t>(*r->buffer,count);
        return r;
    }
    if (kind==CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS) {
        Layout layout;
        const auto left_rows=layout.slot(mul(capacity,8));
        const auto right_rows=layout.slot(mul(capacity,8));
        const auto area1=layout.slot(mul(capacity,8));
        const auto area2=layout.slot(mul(capacity,8));
        const auto overlap=layout.slot(mul(capacity,8));
        const auto area1_validity=layout.slot(capacity);
        const auto area2_validity=layout.slot(capacity);
        const auto overlap_validity=layout.slot(capacity);
        const auto count=layout.slot(8);
        r->buffer=std::make_unique<Buffer>(c,layout.bytes);
        r->values=at<uint64_t>(*r->buffer,left_rows);
        r->right_rows=at<uint64_t>(*r->buffer,right_rows);
        r->area1=at<double>(*r->buffer,area1);
        r->area2=at<double>(*r->buffer,area2);
        r->overlap=at<double>(*r->buffer,overlap);
        r->area1_validity=at<uint8_t>(*r->buffer,area1_validity);
        r->area2_validity=at<uint8_t>(*r->buffer,area2_validity);
        r->overlap_validity=at<uint8_t>(*r->buffer,overlap_validity);
        r->device_count=at<uint64_t>(*r->buffer,count);
        return r;
    }
    Layout layout; const auto a=layout.slot(mul(capacity,kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS ? 1 : kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS ? 9 : 8));
    const bool nullable=kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS || kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS || kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS ||
        kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES || kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS ||
        kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS;
    const bool second=kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS || kind==CUGEO_GEOMETRY_CUDA_RESULT_PAIRS ||
        kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS || kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES ||
        kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS;
    const auto b=nullable ? layout.slot(capacity) : 0; const auto counts=second ? layout.slot(mul(capacity,8)) : 0;
    const auto bitmap=kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS ? layout.slot(capacity/8+(capacity%8!=0)) : 0;
    const auto count=layout.slot(8);
    r->buffer=std::make_unique<Buffer>(c,layout.bytes); r->values=at<uint8_t>(*r->buffer,a); r->validity=nullable ? at<uint8_t>(*r->buffer,b) : nullptr;
    if (kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS) r->validity_bitmap=at<uint8_t>(*r->buffer,bitmap);
    if (second) r->counts=at<int64_t>(*r->buffer,counts);
    r->device_count=at<uint64_t>(*r->buffer,count);
    return r;
}
cugeo_geometry_cuda_status context_create(const cugeo_geometry_cuda_context_options* o,void** out,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        driver(cuInit(0)); CUcontext previous=nullptr; driver(cuCtxGetCurrent(&previous));
        // Preserve a caller's foreign context by refusing to replace it implicitly.
        auto c=std::make_unique<Context>(); c->options=*o;
        if (o->pinned_allocator) c->pinned_allocator=*o->pinned_allocator;
        c->options.pinned_allocator=nullptr;
        int device_count=0; driver(cuDeviceGetCount(&device_count));
        require(o->device_ordinal>=0 && o->device_ordinal<device_count,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"requested CUDA device ordinal is unavailable");
        driver(cuDevicePrimaryCtxRetain(&c->context,o->device_ordinal)); c->retained=true;
        if (previous && previous!=c->context) {
            CUdevice prior_device=0; driver(cuCtxGetDevice(&prior_device)); CUcontext prior_primary=nullptr;
            driver(cuDevicePrimaryCtxRetain(&prior_primary,prior_device)); const bool supported=previous==prior_primary;
            driver(cuDevicePrimaryCtxRelease(prior_device));
            require(supported,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"foreign current CUDA contexts are not supported by this provider");
        }
        Scope scope(c.get());
        uint64_t native_context=0; check(cugeo_geometry_cuda_rt_runtime_identity(&native_context,&c->granularity));
        launched(cugeo_geometry_cuda_cpp_validation_ready(), "device validator readiness/local-memory check failed");
        launched(cugeo_geometry_cuda_cpp_empty_parts_ready(), "empty-part count readiness/local-memory check failed");
        launched(cugeo_geometry_cuda_cpp_wkb_relabel_ready(), "WKB relabel kernel readiness check failed");
        require(native_context==reinterpret_cast<uint64_t>(c->context),CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"runtime primary context identity changed");
        check(cugeo_geometry_cuda_rt_runtime_stream_create(&c->stream));
        if (const auto* host=o->device_allocator) {
            c->allocator=new sx::DeviceAllocator;
            c->allocator->allocate=host->allocate;
            c->allocator->deallocate=host->deallocate;
            c->allocator->release=host->release; c->allocator->owns=host->owns;
            c->allocator->available=host->available;
            c->allocator->user_data=host->user_data;
            c->allocator->stream=static_cast<CUstream>(c->stream);
            c->granularity=sx::DeviceAllocator::alignment;
        }
        c->cap(0); c->releases_limit_state=true; *out=c.release();
    });
}
void context_destroy(void* c) noexcept { delete static_cast<Context*>(c); }
void resource_destroy(void* context,uint32_t kind,void* resource) noexcept {
    auto* c=static_cast<Context*>(context);
    CUcontext previous=nullptr; cuCtxGetCurrent(&previous); cuCtxSetCurrent(c->context);
    int previous_device=0,previous_independent=0;
    cugeo_geometry_cuda_cpp_runtime_binding(c->options.device_ordinal,1,&previous_device,&previous_independent);
    if (kind==CUGEO_GEOMETRY_CUDA_PRIVATE_GEOMETRY) delete static_cast<Geometry*>(resource);
    else if (kind==CUGEO_GEOMETRY_CUDA_PRIVATE_INDEX) delete static_cast<Index*>(resource);
    else if (kind==CUGEO_GEOMETRY_CUDA_PRIVATE_RESULT) delete static_cast<Result*>(resource);
    cugeo_geometry_cuda_cpp_runtime_binding(previous_device,previous_independent,nullptr,nullptr); cuCtxSetCurrent(previous);
}
cugeo_geometry_cuda_status geometry_upload(void* context,const cugeo_geometry_cuda_geometry_desc* input,void** out,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); Scope scope(c); validate(*input);
        const auto& in=*input; auto g=std::make_unique<Geometry>(); g->kind=in.kind;
        g->family_mask=family_mask(in); g->axes_mask=axes_mask(in); g->empty_parts=empty_parts(in);
        present_masks(in,g->present_family_mask,g->present_axes_mask,g->present_point_axes_mask);
        g->allocation_evidence=c->owned_evidence();
        g->rows=in.rows; g->parts=in.parts; g->rings=in.rings; g->vertices=in.vertices;
        g->identity=in.identity;
        Layout layout; const auto co=layout.slot(in.coordinates_bytes),st=layout.slot(in.states_bytes),di=layout.slot(in.dimensions_bytes);
        const auto fa=layout.slot(in.families_bytes),rp=layout.slot(in.row_parts_bytes),pr=layout.slot(in.part_rings_bytes),rc=layout.slot(in.ring_coordinates_bytes);
        const auto labels=layout.slot(in.row_srid_bytes);
        g->buffer=std::make_unique<Buffer>(c,layout.bytes); Drain drain{c}; auto& b=*g->buffer;
        upload(c,at<double>(b,co),in.coordinates,in.coordinates_bytes); upload(c,at<uint8_t>(b,st),in.states,in.states_bytes);
        upload(c,at<uint8_t>(b,di),in.dimensions,in.dimensions_bytes);
        upload(c,at<int32_t>(b,labels),in.row_srid,in.row_srid_bytes);
        if (in.kind==CUGEO_GEOMETRY_CUDA_POINT) {
            g->points={at<double>(b,co),at<uint8_t>(b,st),at<uint8_t>(b,di),in.rows,identity(in.identity)};
            g->points.row_srid=in.row_srid_bytes ? at<int32_t>(b,labels) : nullptr;
        } else {
            upload(c,at<uint8_t>(b,fa),in.families,in.families_bytes); upload(c,at<uint64_t>(b,rp),in.row_parts,in.row_parts_bytes);
            upload(c,at<uint64_t>(b,pr),in.part_rings,in.part_rings_bytes); upload(c,at<uint64_t>(b,rc),in.ring_coordinates,in.ring_coordinates_bytes);
            g->zones={at<double>(b,co),at<uint64_t>(b,rp),at<uint64_t>(b,pr),at<uint64_t>(b,rc),at<uint8_t>(b,st),at<uint8_t>(b,fa),at<uint8_t>(b,di),nullptr,nullptr,in.rows,in.parts,in.rings,in.vertices,identity(in.identity)};
            g->zones.row_srid=in.row_srid_bytes ? at<int32_t>(b,labels) : nullptr;
        }
        drain.retire(); *out=g.release();
    });
}
cugeo_geometry_cuda_status index_prepare(void* context,void* geometry,const cugeo_geometry_cuda_group_keys* keys,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* g=static_cast<Geometry*>(geometry); Scope scope(c);
        Operands operands(c, stats);
        operands.use(g,nullptr,CUGEO_GEOMETRY_CUDA_REGION);
        const auto hints=group_key_hints(*keys);
        Layout layout; const auto values=layout.slot(mul(keys->rows,8)),valid=layout.slot(keys->rows);
        Buffer key_buffer(c,layout.bytes); auto index=std::make_unique<Index>(c); Drain drain{c};
        const auto key_bytes=write_group_keys(c,*keys,at<int64_t>(key_buffer,values),at<uint8_t>(key_buffer,valid));
        auto source=region_source(c,g,stats);
        auto zones=source.zones; zones.ids=at<int64_t>(key_buffer,values); zones.id_valid=at<uint8_t>(key_buffer,valid);
        auto options=c->execution(); cugeo_geometry_cuda_rt_query_stats s{}; uint64_t d2d=0;
        const auto status=cugeo_geometry_cuda::preparation::prepare_device(&zones,&options,c->stream,nullptr,&index->session,&s,&d2d,
            hints.sampled ? &hints.dictionary : nullptr,hints.increasing);
        statistics(c,s,d2d,stats,true); stats->h2d_bytes=add(stats->h2d_bytes,key_bytes); check(status);
        index->bytes=s.retained_bytes; c->owned=add(c->owned,index->bytes); c->owned_changed();
        index->family_mask=g->family_mask;
        index->empty_parts=g->empty_parts;
        index->axes_mask=g->axes_mask;
        index->identity=zones.identity; index->rows=zones.rows; index->groups=cugeo_geometry_cuda_cpp_prepared_group_count(index->session);
        const auto version=group_key_version(*keys,zones.identity); index->key_hi=version.hi; index->key_lo=version.lo;
        cugeo_geometry_cuda_prepared_view prepared_view{}; prepared_view.struct_size=sizeof(prepared_view); prepared_view.abi_version=1;
        check(cugeo_geometry_cuda_cpp_get_prepared_view(index->session,&prepared_view));
        if (zones.rows) point_region_path(prepared_view,false,
            &index->point_region_branch,&index->point_region_fallback);
        stats->point_region_path.branch=index->point_region_branch;
        stats->point_region_path.fallback_reason=index->point_region_fallback;
        stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&key_buffer});
        *out=index.release();
    });
}
cugeo_geometry_cuda_status evaluate_pairs(void* context,void* point_resource,void* region_resource,const cugeo_geometry_cuda_pairs_request* request,void* cancel,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* p=static_cast<Geometry*>(point_resource); auto* z=static_cast<Geometry*>(region_resource); Scope scope(c);
        require(request->target_count == p->rows && (!request->target_count || request->targets),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "target span/extent mismatch");
        require(!request->targets || reinterpret_cast<uintptr_t>(request->targets)%8==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned targets");
        for (uint64_t i = 0; i < request->target_count; ++i)
            require(request->targets[i] == UINT64_MAX || request->targets[i] < z->rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "target index outside original region rows");
        Buffer targets(c,mul(request->target_count,8)); Drain drain{c};
        upload(c,targets.address,request->targets,mul(request->target_count,8));
        stats->h2d_bytes=add(stats->h2d_bytes,mul(request->target_count,8));
        Operands operands(c, stats);
        operands.pairs(p,z,request->target_count,nullptr,static_cast<const uint64_t*>(targets.address),
            0,1,0,1,nullptr,static_cast<CUstream>(c->stream),false,false,false,CUGEO_GEOMETRY_CUDA_POINT,CUGEO_GEOMETRY_CUDA_REGION);
        require_areal_families(z->family_mask);
        const auto map=operands.mapping(z);
        launched(cugeo_geometry_cuda_cpp_wkb_operand_remap(static_cast<uint64_t*>(targets.address),request->target_count,
            map.keys,map.count,c->stream,&stats->primitive_calls),"operand target remap failed");
        const auto point_view=operands.points(p);
        auto result=make_result(c,CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS,point_view.rows);
        auto options=c->execution(); cugeo_geometry_cuda_rt_query_stats s{}; uint64_t d2d=0;
        const auto status=cugeo_geometry_cuda_cpp_intersects_pairs_stream(&point_view,&z->zones,static_cast<uint64_t*>(targets.address),&options,c->stream,static_cast<cugeo_geometry_cuda_rt_cancel_token*>(cancel),
            static_cast<uint8_t*>(result->values),result->validity,result->capacity,&s,&d2d);
        statistics(c,s,d2d,stats); check(status);
        result->length=s.output_count; stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&targets}); *out=result.release();
    });
}
cugeo_geometry_cuda_status grouped_counts(void* context,void* point_resource,void* index_resource,void* cancel,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    const auto* points=static_cast<const Geometry*>(point_resource);
    const auto* index=static_cast<const Index*>(index_resource);
    if (points->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || index->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) {
        cugeo_geometry_cuda_prepared_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_prepared_request);
        request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;
        request.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;request.left_count=points->rows;
        const auto& tag=index->identity;
        request.expected_region_identity={tag.hi,tag.lo,tag.assurance_hi,tag.assurance_lo,
                                           tag.assurance,tag.srid,tag.srid_mode};
        request.expected_key_version_hi=index->key_hi;request.expected_key_version_lo=index->key_lo;
        return execute_prepared(context,point_resource,index_resource,&request,cancel,out,stats,d);
    }
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* p=static_cast<Geometry*>(point_resource); auto* index=static_cast<Index*>(index_resource); Scope scope(c);
        require_areal_families(index->family_mask);
        stats->runtime_baseline=c->residency(); AllocationPlan plan(c,stats);
        PointWindows points(c,stats,p);
        points.admit(0,index->rows ? p->rows : 0);
        const cugeo_geometry_cuda_cpp_point_windows windows{&points,PointWindows::batch,PointWindows::room};
        const auto input=points.view;
        auto result=make_result(c,CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS,index->groups); Drain drain{c};
        auto options=c->execution(); cugeo_geometry_cuda_rt_query_stats s{}; uint64_t d2d=0;
        const auto status=cugeo_geometry_cuda_cpp_execute_counts_dense_stream(index->session,&input,&index->identity,&options,c->stream,static_cast<cugeo_geometry_cuda_rt_cancel_token*>(cancel),
            static_cast<int64_t*>(result->values),result->validity,result->counts,result->device_count,result->capacity,&s,&d2d,p->wkb ? &windows : nullptr);
        statistics(c,s,d2d,stats);
        if (status && points.diagnostic.status) throw Failure(points.diagnostic.status,points.diagnostic.message);
        check(status); stats->retained_bytes=retained_bytes(index,{result->buffer.get()}); result->length=s.output_count; *out=result.release();
        stats->refinement_pairs=stats->candidate_pairs;
        stats->point_region_path.branch=index->point_region_branch;
        stats->point_region_path.fallback_reason=index->point_region_fallback;
        record_index_reuse(index);
    });
}
cugeo_geometry_cuda_status result_info(void*,void* resource,cugeo_geometry_cuda_result_info* out,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] { auto* r=static_cast<Result*>(resource); out->kind=r->kind; out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        out->capacity=r->capacity; out->length=r->length; out->owned_device_bytes=add(r->buffer->bytes,r->secondary ? r->secondary->bytes : 0); out->host_output_bytes=r->host_bytes; });
}
cugeo_geometry_cuda_status result_copy(void* context,void* resource,uint32_t kind,void* values,uint8_t* validity,void* counts,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* r=static_cast<Result*>(resource); Scope scope(c);
        require(r->kind==kind,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"wrong result export kind");
        require(capacity>=r->length,CUGEO_GEOMETRY_CUDA_CAPACITY,"host output capacity below logical length");
        const bool nullable=kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS || kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS || kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS ||
            kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES || kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS ||
            kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS;
        const bool second=kind==CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS || kind==CUGEO_GEOMETRY_CUDA_RESULT_PAIRS ||
            kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS || kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES ||
            kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS;
        require(!r->length || (values && (!nullable || validity) && (!second || counts)),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing host output span");
        Drain drain{c}; download(c,values,r->values,mul(r->length,kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS ? 1 : kind==CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS ? 9 : 8)); if (nullable) download(c,validity,r->validity,r->length);
        if (second) download(c,counts,r->counts,mul(r->length,8));
        drain.retire();
    });
}
cugeo_geometry_cuda_status result_copy_region_pair_areas(
    void* context,void* resource,uint64_t* left_rows,uint64_t* right_rows,
    double* area1,double* area2,double* overlap,uint8_t* area1_validity,
    uint8_t* area2_validity,uint8_t* overlap_validity,uint64_t capacity,
    cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);auto* r=static_cast<Result*>(resource);
        Scope scope(c);
        require(r->kind==CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"wrong result export kind");
        require(capacity>=r->length,CUGEO_GEOMETRY_CUDA_CAPACITY,"host output capacity below logical length");
        require(!r->length || (left_rows && right_rows && area1 && area2 && overlap &&
            area1_validity && area2_validity && overlap_validity),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing host output span");
        Drain drain{c};const auto ids_bytes=mul(r->length,8);
        download(c,left_rows,r->values,ids_bytes);download(c,right_rows,r->right_rows,ids_bytes);
        download(c,area1,r->area1,ids_bytes);download(c,area2,r->area2,ids_bytes);
        download(c,overlap,r->overlap,ids_bytes);
        download(c,area1_validity,r->area1_validity,r->length);
        download(c,area2_validity,r->area2_validity,r->length);
        download(c,overlap_validity,r->overlap_validity,r->length);drain.retire();
    });
}
cugeo_geometry_cuda_status result_copy_point_region_nearest_pairs(
    void* context,void* resource,uint64_t* query_rows,uint64_t* target_rows,
    double* distances,uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);auto* r=static_cast<Result*>(resource);
        Scope scope(c);
        require(r->kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"wrong result export kind");
        require(capacity>=r->length,CUGEO_GEOMETRY_CUDA_CAPACITY,
                "host output capacity below logical length");
        require(!r->length || (query_rows && target_rows && distances),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing host output span");
        Drain drain{c};const auto bytes=mul(r->length,8);
        download(c,query_rows,r->values,bytes);
        download(c,target_rows,r->right_rows,bytes);
        download(c,distances,r->distance,bytes);drain.retire();
    });
}
cugeo_geometry_cuda_status result_copy_point_region_knn_bound(
    void* context,void* resource,uint64_t* query_rows,double* bounds,
    uint64_t capacity,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);auto* r=static_cast<Result*>(resource);
        Scope scope(c);
        require(r->kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"wrong result export kind");
        require(capacity>=r->length,CUGEO_GEOMETRY_CUDA_CAPACITY,
                "host output capacity below logical length");
        require(!r->length || (query_rows && bounds),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing host output span");
        Drain drain{c};const auto bytes=mul(r->length,8);
        download(c,query_rows,r->values,bytes);
        download(c,bounds,r->distance,bytes);drain.retire();
    });
}
cugeo_geometry_cuda_status context_identity(void* context,void** out,int32_t* ordinal,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] { auto* c=static_cast<Context*>(context); *out=c->context; *ordinal=c->options.device_ordinal; });
}
void stream_owner(Context* c,CUstream stream) {
    require(stream && stream!=CU_STREAM_LEGACY && stream!=CU_STREAM_PER_THREAD,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"an explicit nondefault stream is required");
    CUcontext owner=nullptr; driver(cuStreamGetCtx(stream,&owner));
    require(owner==c->context,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"stream belongs to another CUDA context");
}
void disjoint_output(const DeviceRange& output,std::initializer_list<DeviceRange> inputs,const char* message) {
    const auto begin=reinterpret_cast<uintptr_t>(output.pointer);
    for (const auto& input:inputs) {
        const auto other=reinterpret_cast<uintptr_t>(input.pointer);
        require(!output.bytes || !input.bytes ||
                    (begin<other ? other-begin>=output.bytes : begin-other>=input.bytes),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,message);
    }
}
void device_span(Context* c,const void* pointer,uint64_t bytes) {
    if (!bytes) return;
    const auto address=reinterpret_cast<CUdeviceptr>(pointer);
    // Runtime-owned buffers use CUDA virtual-memory mappings. Those mappings
    // deliberately have no allocation owner for cuMemGetAddressRange and may
    // report a null CU_POINTER_ATTRIBUTE_CONTEXT. Admit an exact logical span
    // from this provider context before applying the external-allocation path.
    for (const auto* buffer=c->live_buffers;buffer;buffer=buffer->next) {
        const auto begin=reinterpret_cast<CUdeviceptr>(buffer->address);
        if (address<begin || address-begin>=buffer->extent) continue;
        const auto offset=address-begin;
        require(offset<=buffer->logical_bytes &&
                    bytes<=buffer->logical_bytes-offset,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "device span exceeds its provider-owned logical buffer");
        return;
    }
    CUmemorytype memory_type=static_cast<CUmemorytype>(0); CUcontext owner=nullptr; int ordinal=-1; unsigned managed=0,is_mapped=0;
    CUmemoryPool pool=nullptr;
    CUpointer_attribute attributes[]={CU_POINTER_ATTRIBUTE_MEMORY_TYPE,CU_POINTER_ATTRIBUTE_CONTEXT,
        CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,CU_POINTER_ATTRIBUTE_IS_MANAGED,CU_POINTER_ATTRIBUTE_MAPPED,
        CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE};
    void* values[]={&memory_type,&owner,&ordinal,&managed,&is_mapped,&pool};
    // Unlike the single-attribute API, this documented query returns null/default
    // attributes for an invalid pointer without producing a CUDA API error.
    driver(cuPointerGetAttributes(6,attributes,values,address));
    require(memory_type==CU_MEMORYTYPE_DEVICE && !managed,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"device span requires a non-managed device allocation");
    require(is_mapped,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"device span requires mapped device storage");
    // Pool memory has no owning context: only the caller's pool, or the
    // host allocator's word that it made the span, stands in.
    const bool caller_pool=!owner && pool && pool==c->pool();
    const bool host_owned=c->allocator && c->allocator->owns &&
                          c->allocator->owns(c->allocator->user_data,pointer,bytes)!=0;
    require((owner==c->context || caller_pool || host_owned) && ordinal==c->options.device_ordinal,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"device span belongs to another context/device");
    CUdeviceptr base=0; size_t mapped=0;
    const auto status=cuMemGetAddressRange(&base,&mapped,address);
    require(status!=CUDA_ERROR_INVALID_VALUE,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unmapped CUDA device pointer"); driver(status);
    require(address>=base && address-base<=mapped && bytes<=mapped-(address-base),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"device span exceeds its mapped allocation");
}
struct Lease {
    Context* owner;
    CUstream consumer;
    Lease(Context* context,CUstream stream):owner(context),consumer(stream) {
        owner->reserve_host(sizeof(Lease),"device lease exceeds host budget");
    }
    ~Lease() { owner->release_host(sizeof(Lease)); }
};
static_assert(sizeof(Lease)==2*sizeof(void*),"lease host charge must be exact");
namespace wkb {
// Diagnostic reason per CUGEO_GEOMETRY_CUDA_WKB_ROW_* failure status (10..25).
const char* reason(uint32_t status) {
    static const char* reasons[]={"invalid byte order","truncated record","count overflow","invalid offset",
        "unsupported dimensional or EWKB type","unsupported geometry family GeometryCollection",
        "unsupported WKB geometry type","embedded family mismatch","trailing bytes",
        "invalid ring or line: too few points","invalid ring: not closed","non-finite coordinate",
        "unsupported geometry family","embedded dimension mismatch","embedded EWKB SRID",
        "EWKB SRID differs from the column SRID","invalid hexadecimal WKB text"};
    return status>=CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE && status<=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX
        ? reasons[status-CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE] : "malformed record";
}
// A well-formed record of a family, dimension encoding or nesting this
// decoder does not execute is a capability gap, not malformed input.
bool capability_gap(uint32_t status) {
    return status==CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_DIMENSION || status==CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION ||
        status==CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY || status==CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED ||
        status==CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID;
}
// The rejections CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED admits: malformed records, the
// failures that are neither a capability gap nor SRID_MISMATCH, as bit
// (status - CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE).
uint32_t malformed_statuses() {
    uint32_t statuses=0;
    for (uint32_t status=CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE;status<=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX;++status)
        if (!capability_gap(status) && status!=CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH)
            statuses|=1u<<(status-CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE);
    return statuses;
}
// The diagnostic of a decode that fails on `failures`.
std::string message(const cugeo_geometry_cuda_cpp_wkb_failures& failures) {
    static const char* families[]={"Point","LineString","Polygon","MultiPoint","MultiLineString",
        "MultiPolygon","GeometryCollection"};
    char message[192];
    int length=failures.first_status==CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED &&
               failures.first_family>=1 && failures.first_family<=7
        ? std::snprintf(message,sizeof(message),"invalid WKB row %llu: unsupported geometry family %s",
                        static_cast<unsigned long long>(failures.first_row),families[failures.first_family-1])
        : std::snprintf(message,sizeof(message),"invalid WKB row %llu: %s",
                        static_cast<unsigned long long>(failures.first_row),reason(failures.first_status));
    if (failures.failed_rows>1 && length>0 && size_t(length)<sizeof(message))
        std::snprintf(message+length,sizeof(message)-size_t(length)," (%llu failing rows)",
                      static_cast<unsigned long long>(failures.failed_rows));
    return message;
}
[[noreturn]] void reject(const cugeo_geometry_cuda_cpp_wkb_failures& failures) {
    throw Failure(failures.first_status==CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH ? CUGEO_GEOMETRY_CUDA_CRS_MISMATCH
                  : capability_gap(failures.first_status) ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                  message(failures).c_str());
}
// Column facts of the structural scan, reported whenever it completed.
void report_facts(cugeo_geometry_cuda_cuda_wkb_decode_report* report,const cugeo_geometry_cuda_cpp_wkb_status& status,uint32_t family_mask) {
    if (!report) return;
    report->family_mask=family_mask;report->axes_mask=status.axes_mask();
    report->nonempty_multipolygon=status.nonempty_multipolygon();
    report->srid_min=status.srid_min;report->srid_max=status.srid_max;
    report->first_point_row=status.first_point_row;report->first_region_row=status.first_region_row;
}
void disjoint_from_column(const cugeo_geometry_cuda_cuda_wkb_column_desc* input,const DeviceRange& output,const char* message) {
    disjoint_output(output,{{input->payload,input->payload_bytes},{input->offsets,input->offsets_bytes},
                            {input->validity,input->validity_bytes}},message);
}
// The checks every device WKB column pass shares: owner, stream, identity,
// 64-bit domains, offsets, payload, validity and the optional per-row
// outputs. Returns the offset width. `decoding` adds the decoder's region
// prefix-scan domain, checked in the same order as before the split.
uint32_t validate_column(Context* c,const cugeo_geometry_cuda_cuda_wkb_column_desc* input,bool decoding) {
    constexpr uint32_t families=CUGEO_GEOMETRY_CUDA_FAMILY_POINT|CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING|CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON|
        CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT|CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING|CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    const auto declared=input->declared_family_mask;
    require((declared&~families)==0 &&
            (input->kind!=CUGEO_GEOMETRY_CUDA_POINT || (declared&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT))==0) &&
            (input->kind!=CUGEO_GEOMETRY_CUDA_REGION || (declared&CUGEO_GEOMETRY_CUDA_FAMILY_POINT)==0),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB declared families differ from the requested kind");
    require(input->device_ordinal==c->options.device_ordinal && input->cuda_context==c->context,
            CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"WKB column context/device mismatch");
    stream_owner(c,input->producer_stream); assurance(input->identity);
    // Offsets, sizes and counts are 64-bit throughout. The decoder's
    // narrower internal domains are the packed per-ring payload source
    // (60-bit offset) and, for regions, the CUB struct scan's int tile
    // count (CUGEO_GEOMETRY_CUDA_CPP_WKB_SCAN_COUNT_LIMIT).
    const uint32_t input_offset_width=(input->flags&CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64) ? 8 : 4;
    require(input->rows<(uint64_t(1)<<56),CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB row count exceeds the decoder's 2^56-row domain");
    require(input->payload_bytes<(uint64_t(1)<<CUGEO_GEOMETRY_CUDA_CPP_WKB_RING_OFFSET_BITS),CUGEO_GEOMETRY_CUDA_CAPACITY,
            "WKB payload exceeds the decoder's 2^60-byte offset domain");
    require(!decoding || input->kind==CUGEO_GEOMETRY_CUDA_POINT || input->rows<CUGEO_GEOMETRY_CUDA_CPP_WKB_SCAN_COUNT_LIMIT,CUGEO_GEOMETRY_CUDA_CAPACITY,
            "WKB region row count exceeds the decoder's prefix-scan domain");
    require(input->offsets_bytes==mul(add(input->rows,1),input_offset_width),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB offsets span/extent mismatch");
    require(input->offsets && reinterpret_cast<uintptr_t>(input->offsets)%input_offset_width==0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing or misaligned WKB offsets");
    device_span(c,input->offsets,input->offsets_bytes); device_span(c,input->payload,input->payload_bytes);
    if (input->validity_encoding==CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID) {
        require(!input->validity && !input->validity_bytes && !input->validity_bit_offset,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"all-valid WKB column has bitmap state");
    } else {
        const auto bits=input->rows ? add(input->validity_bit_offset,input->rows) : 0;
        const auto needed=input->rows ? add(bits,7)/8 : 0;
        require((!needed || input->validity) && input->validity_bytes>=needed &&
                (!input->validity_bytes || input->validity),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB validity bitmap span/extent mismatch");
        device_span(c,input->validity,input->validity_bytes);
    }
    const auto rows=input->rows;
    // Optional per-row outputs: exact extents, or absent.
    require(input->row_status ? input->row_status_bytes==rows : !input->row_status_bytes,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB row status span/extent mismatch");
    require(input->row_srid ? input->row_srid_bytes==mul(rows,4) &&
                reinterpret_cast<uintptr_t>(input->row_srid)%4==0 : !input->row_srid_bytes,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB row SRID span/extent mismatch or misaligned");
    if (input->row_status) device_span(c,input->row_status,input->row_status_bytes);
    if (input->row_srid) device_span(c,input->row_srid,input->row_srid_bytes);
    disjoint_from_column(input,{input->row_status,input->row_status_bytes},"WKB row status overlaps an input span");
    disjoint_from_column(input,{input->row_srid,input->row_srid_bytes},"WKB row SRID overlaps an input span");
    return input_offset_width;
}
}
cugeo_geometry_cuda_status geometry_decode_wkb(void* context,const cugeo_geometry_cuda_cuda_wkb_column_desc* input,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); Scope scope(c);
        const uint32_t input_offset_width=wkb::validate_column(c,input,true);
        const bool hex=(input->flags&CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX)!=0;
        const auto rows=input->rows;
        const bool per_value=input->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        const auto decode_flags=input->flags | (per_value ? CUGEO_GEOMETRY_CUDA_CPP_WKB_PER_VALUE_SRID : 0u);
        Event ready; driver(cuEventRecord(ready.value,input->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
        stats->runtime_baseline=c->residency();
        AllocationPlan allocation(c,stats);
        // CUGEO_GEOMETRY_CUDA_ANY scans with region counts, so one pass serves either layout.
        const bool counted=input->kind!=CUGEO_GEOMETRY_CUDA_POINT;

        // Hexadecimal text is decoded first into a transient binary column
        // (int64 offsets, one CUB scan, one 8-byte total read); every later
        // pass reads that column. Rows the hex plan rejects decode to zero
        // bytes and take their hex status after the structural scan.
        const uint8_t* payload=input->payload; uint64_t payload_bytes=input->payload_bytes;
        const void* offsets=input->offsets; uint32_t offset_width=input_offset_width;
        std::unique_ptr<Buffer> hex_scratch,hex_payload; uint8_t* hex_status=nullptr;
        if (hex) {
            uint64_t hex_scan_bytes=0;
            launched(cugeo_geometry_cuda_cpp_wkb_hex_scan_scratch(rows,&hex_scan_bytes,c->stream),
                     "hex WKB prefix-scan query failed");
            Layout hex_layout;const auto decoded_offsets_offset=hex_layout.slot(mul(add(rows,1),8));
            const auto hex_status_offset=hex_layout.slot(rows);const auto hex_scan_offset=hex_layout.slot(hex_scan_bytes);
            hex_scratch=std::make_unique<Buffer>(c,hex_layout.bytes);
            auto* decoded_offsets=at<int64_t>(*hex_scratch,decoded_offsets_offset);
            hex_status=at<uint8_t>(*hex_scratch,hex_status_offset);
            int64_t decoded_total=0;
            {
                Drain hex_drain{c};
                launched(cugeo_geometry_cuda_cpp_wkb_hex_plan(input->payload,input->payload_bytes,input->offsets,offset_width,
                             input->validity,input->validity_bit_offset,rows,hex_status,decoded_offsets,
                             at<uint8_t>(*hex_scratch,hex_scan_offset),hex_scan_bytes,c->stream,
                             &stats->kernel_launches,&stats->primitive_calls),
                         "hex WKB plan failed");
                download(c,&decoded_total,decoded_offsets+rows,sizeof(decoded_total));hex_drain.retire();
            }
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(decoded_total));stats->scalar_reads=add(stats->scalar_reads,1);
            require(decoded_total>=0 && uint64_t(decoded_total)<=input->payload_bytes/2,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    "hex WKB decoded size exceeds its text");
            hex_payload=std::make_unique<Buffer>(c,uint64_t(decoded_total));
            {
                Drain hex_drain{c};
                launched(cugeo_geometry_cuda_cpp_wkb_hex_decode(input->payload,input->offsets,offset_width,rows,hex_status,
                             decoded_offsets,at<uint8_t>(*hex_payload,0),c->stream,&stats->kernel_launches),
                         "hex WKB decode failed");
            }
            payload=at<uint8_t>(*hex_payload,0);payload_bytes=uint64_t(decoded_total);
            offsets=decoded_offsets;offset_width=8;
        }

        // One decode of the column: the passes below over `validity`, ending in
        // the failure summary of the final row statuses. statuses is the caller's
        // span or null (scratch); hex_rejections merges the hex plan's statuses.
        struct Pass {
            std::unique_ptr<Geometry> geometry;
            std::unique_ptr<Buffer> scratch,ring_sources,storage_scratch,labels;
            cugeo_geometry_cuda_cpp_wkb_failures failures{};
            cugeo_geometry_cuda_cpp_wkb_status facts{};
            uint8_t* row_status=nullptr;
        };
        auto decode=[&](const uint8_t* validity,uint64_t validity_bit_offset,uint8_t* statuses,
                        const uint8_t* hex_rejections) {
        Pass pass;
        if (per_value) pass.labels=std::make_unique<Buffer>(c,mul(rows,4));
        auto* labels=per_value ? at<int32_t>(*pass.labels,0) : input->row_srid;
        // Decode scratch is one allocation: [counts rows+1 | status] (regions;
        // counts[rows], the scanned totals, and the column facts are contiguous
        // so one read returns both), the CUB scan temp, the failure summary and
        // its CUB reduce temp, and the row statuses when the caller supplies no
        // span. Regions allocate one more decode-only buffer in phase two, the
        // per-ring payload sources, once the ring total is known.
        Layout scratch_layout;uint64_t counts_offset=0,status_offset=0,scan_offset=0,scan_bytes=0;
        if (counted) {
            launched(cugeo_geometry_cuda_cpp_wkb_scan_scratch(add(rows,1),&scan_bytes,c->stream), "WKB prefix-scan query failed");
            const auto counts_bytes=mul(add(rows,1),sizeof(cugeo_geometry_cuda_cpp_wkb_counts));
            counts_offset=scratch_layout.slot(add(counts_bytes,sizeof(cugeo_geometry_cuda_cpp_wkb_status)));
            status_offset=counts_offset+counts_bytes;scan_offset=scratch_layout.slot(scan_bytes);
        } else status_offset=scratch_layout.slot(sizeof(cugeo_geometry_cuda_cpp_wkb_status));
        uint64_t reduce_bytes=0;
        launched(cugeo_geometry_cuda_cpp_wkb_failure_scratch(rows,&reduce_bytes,c->stream), "WKB failure-summary query failed");
        const auto failures_offset=scratch_layout.slot(sizeof(WithEmptyParts<cugeo_geometry_cuda_cpp_wkb_failures>));
        const auto reduce_offset=scratch_layout.slot(reduce_bytes);
        const auto row_status_offset=statuses ? 0 : scratch_layout.slot(rows);
        pass.scratch=std::make_unique<Buffer>(c,scratch_layout.bytes);auto& scratch=*pass.scratch;
        auto* counts=counted ? at<cugeo_geometry_cuda_cpp_wkb_counts>(scratch,counts_offset) : nullptr;
        auto* status=at<cugeo_geometry_cuda_cpp_wkb_status>(scratch,status_offset);
        auto* row_status=statuses ? statuses : at<uint8_t>(scratch,row_status_offset);
        pass.row_status=row_status;
        struct { cugeo_geometry_cuda_cpp_wkb_counts totals; cugeo_geometry_cuda_cpp_wkb_status status; } evidence{};
        static_assert(sizeof(evidence)==sizeof(cugeo_geometry_cuda_cpp_wkb_counts)+sizeof(cugeo_geometry_cuda_cpp_wkb_status),
                      "WKB evidence block must be the contiguous totals+status tail");
        {
            // Every asynchronous operation in this phase references scratch.
            // Drain must retire the stream before it unwinds on a failure.
            Drain scan_drain{c};
            launched(cugeo_geometry_cuda_cpp_wkb_status_init(status,c->stream,&stats->kernel_launches),
                     "WKB status initialization failed");
            launched(cugeo_geometry_cuda_cpp_wkb_scan_rows(payload,payload_bytes,offsets,offset_width,validity,
                         validity_bit_offset,rows,input->kind,input->identity.srid,
                         decode_flags,counts,status,row_status,labels,
                         c->stream,&stats->kernel_launches),
                     "WKB structural scan launch failed");
            if (hex_rejections)
                launched(cugeo_geometry_cuda_cpp_wkb_hex_apply(hex_rejections,rows,row_status,labels,c->stream,
                             &stats->kernel_launches),
                         "hex WKB status merge failed");
            if (counted) {
                launched(cugeo_geometry_cuda_cpp_wkb_exclusive_scan(counts,add(rows,1),at<uint8_t>(scratch,scan_offset),scan_bytes,
                             c->stream,&stats->primitive_calls),
                         "WKB prefix scan failed");
                download(c,&evidence,counts+rows,sizeof(evidence));
            } else download(c,&evidence.status,status,sizeof(evidence.status));
            if (per_value && input->row_srid && rows)
                driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(input->row_srid),
                    reinterpret_cast<CUdeviceptr>(labels),mul(rows,4),static_cast<CUstream>(c->stream)));
            scan_drain.retire();
        }
        stats->d2h_bytes=add(stats->d2h_bytes,counted ? sizeof(evidence) : sizeof(evidence.status));
        stats->scalar_reads=add(stats->scalar_reads,1);
        pass.facts=evidence.status;
        const uint32_t family_mask=evidence.status.family_mask;
        // Under RECORD_SRID the decoded records' one SRID labels the geometry.
        auto identity_out=input->identity;
        const bool record_srid=(input->flags&CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID)!=0;
        if (record_srid && evidence.status.srid_min==evidence.status.srid_max) {
            identity_out.srid=evidence.status.srid_min;
        }
        require(input->declared_family_mask==0 || (family_mask&~input->declared_family_mask)==0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB row family outside the declared families");
        const uint32_t schema_family_mask=family_mask ? family_mask : input->declared_family_mask;
        if (family_mask&CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION) {
            // A GeometryCollection row has no normalized layout: the column is
            // published as WKB storage, which keeps every row's record.
            require(!(input->flags&CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY) ||
                        evidence.status.axes_mask()==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                    "a WKB column with a GeometryCollection row keeps its Z and M ordinates: "
                    "CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY applies to XY records only");
            uint64_t sum_bytes=0,copy_bytes=0;
            launched(cugeo_geometry_cuda_cpp_export_scan_scratch(add(rows,1),&sum_bytes,c->stream),
                     "WKB storage prefix-sum query failed");
            launched(cugeo_geometry_cuda_cpp_wkb_carrier_copy(payload,offsets,offset_width,rows,nullptr,nullptr,nullptr,
                         &copy_bytes,c->stream,nullptr,nullptr),
                     "WKB storage copy query failed");
            // The storage's offsets, states, dimensions and families have the
            // same layout in this scratch and in the output.
            Layout prefix;
            const auto positions_offset=prefix.slot(mul(add(rows,1),8)),states_offset=prefix.slot(rows),
                       dimensions_offset=prefix.slot(rows),families_offset=prefix.slot(rows);
            // The failure summary and a copy of the payload total sit together,
            // so one read returns both.
            struct Evidence { cugeo_geometry_cuda_cpp_wkb_failures failures; uint64_t total; };
            Layout work=prefix;
            const auto sum_offset=work.slot(sum_bytes),copy_offset=work.slot(copy_bytes),
                       evidence_offset=work.slot(sizeof(Evidence));
            pass.storage_scratch=std::make_unique<Buffer>(c,work.bytes);auto& storage=*pass.storage_scratch;
            auto* positions=at<uint64_t>(storage,positions_offset);
            auto* evidence_device=at<Evidence>(storage,evidence_offset);
            Evidence evidence{};
            {
                Drain drain{c};
                launched(cugeo_geometry_cuda_cpp_wkb_carrier_rows(payload,offsets,offset_width,rows,row_status,positions,
                             at<uint8_t>(storage,states_offset),at<uint8_t>(storage,dimensions_offset),
                             at<uint8_t>(storage,families_offset),c->stream,&stats->kernel_launches),
                         "WKB storage row pass failed");
                launched(cugeo_geometry_cuda_cpp_export_scan(positions,add(rows,1),at<uint8_t>(storage,sum_offset),sum_bytes,
                             c->stream,&stats->primitive_calls),
                         "WKB storage prefix sum failed");
                launched(cugeo_geometry_cuda_cpp_wkb_summarize_failures(payload,offsets,offset_width,row_status,rows,
                             &evidence_device->failures,at<uint8_t>(scratch,reduce_offset),reduce_bytes,c->stream,
                             &stats->primitive_calls),
                         "WKB failure summary failed");
                driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(&evidence_device->total),
                                         reinterpret_cast<CUdeviceptr>(positions+rows),8,
                                         static_cast<CUstream>(c->stream)));
                download(c,&evidence,evidence_device,sizeof(evidence));
                drain.retire();
            }
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(evidence));
            stats->scalar_reads=add(stats->scalar_reads,1);
            pass.failures=evidence.failures;
            const uint64_t total=evidence.total;
            if (pass.failures.failed_rows) return pass;
            Layout layout=prefix;const auto payload_offset=layout.slot(total);
            auto output=std::make_unique<Buffer>(c,layout.bytes);
            cugeo_geometry_cuda_cpp_wkb_view view{rows,at<int64_t>(*output,positions_offset),mul(add(rows,1),8),
                at<uint8_t>(*output,payload_offset),total,at<uint8_t>(*output,states_offset),rows,
                at<uint8_t>(*output,dimensions_offset),rows,at<uint8_t>(*output,families_offset),rows,nullptr,0};
            view.row_srid=per_value ? labels : nullptr;
            // The copied records keep their root SRID bytes; a record or
            // explicit SRID policy may label the column otherwise.
            view.explicit_srid=record_srid || (input->flags&CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID)!=0;
            cugeo_geometry_cuda_cpp_wkb_summary summary{};
            {
                Drain drain{c};
                // Slot by slot: the alignment padding between slots is never written.
                for (const auto& [offset,bytes]:{std::pair{positions_offset,mul(add(rows,1),8)},
                         std::pair{states_offset,rows},std::pair{dimensions_offset,rows},
                         std::pair{families_offset,rows}})
                    if (bytes)
                        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(at<uint8_t>(*output,offset)),
                                                 reinterpret_cast<CUdeviceptr>(at<uint8_t>(storage,offset)),bytes,
                                                 static_cast<CUstream>(c->stream)));
                launched(cugeo_geometry_cuda_cpp_wkb_carrier_copy(payload,offsets,offset_width,rows,positions,
                             at<uint8_t>(*output,payload_offset),at<uint8_t>(storage,copy_offset),&copy_bytes,
                             c->stream,&stats->kernel_launches,&stats->primitive_calls),
                         "WKB storage copy failed");
                summary=validate_wkb(c,*output,view,identity_out.srid,stats,true);
                drain.settled();
            }
            pass.geometry=std::make_unique<Geometry>(std::move(output),view,summary,identity_out);
            pass.geometry->label_storage=std::move(pass.labels);
            return pass;
        }
        uint32_t kind=input->kind;
        if (kind==CUGEO_GEOMETRY_CUDA_ANY) {
            const bool regions=(schema_family_mask&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT))!=0;
            kind=regions ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
        }
        const bool region=kind==CUGEO_GEOMETRY_CUDA_REGION;
        // A Point-only CUGEO_GEOMETRY_CUDA_ANY scan counted each Point's region-layout
        // image; the Point layout has no parts or rings.
        const uint64_t parts=region ? evidence.totals.parts : 0,rings=region ? evidence.totals.rings : 0,
            vertices=region ? evidence.totals.vertices : rows;

        // Rows the structural scan rejected own nothing and decode like NULL
        // rows, so the passes below run over any column and finish every row
        // status; the failure summary then decides.
        pass.geometry=std::make_unique<Geometry>();auto& geometry=pass.geometry;geometry->kind=kind;
        const uint8_t default_family=kind==CUGEO_GEOMETRY_CUDA_POINT ? 1 : 3;
        geometry->family_mask=schema_family_mask ? schema_family_mask : 1u<<(default_family-1);
        const uint32_t project_xy=input->flags&CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY;
        geometry->axes_mask=project_xy || !evidence.status.axes_mask() ? uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY)
                                                                     : evidence.status.axes_mask();
        geometry->present_family_mask=family_mask;
        geometry->present_axes_mask=!family_mask ? 0u : project_xy ? uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY)
                                                                   : evidence.status.present_axes_mask();
        geometry->present_point_axes_mask=!(family_mask&CUGEO_GEOMETRY_CUDA_FAMILY_POINT) ? 0u
            : project_xy ? uint32_t(CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) : evidence.status.present_point_axes_mask();
        geometry->allocation_evidence=c->owned_evidence();geometry->rows=rows;
        geometry->parts=parts;geometry->rings=rings;geometry->vertices=vertices;geometry->identity=identity_out;
        Layout layout;const auto co=layout.slot(mul(vertices,32)),st=layout.slot(rows),di=layout.slot(rows);
        uint64_t fa=0,row_parts=0,part_rings=0,ring_coordinates=0;
        if (region) {
            fa=layout.slot(rows);row_parts=layout.slot(mul(add(rows,1),8));
            part_rings=layout.slot(mul(add(parts,1),8));ring_coordinates=layout.slot(mul(add(rings,1),8));
        }
        geometry->buffer=std::make_unique<Buffer>(c,layout.bytes);auto& output=*geometry->buffer;
        // Per-ring payload sources for the vertex-parallel copy; decode scratch only.
        pass.ring_sources=std::make_unique<Buffer>(c,region ? mul(rings,8) : 0);auto& ring_sources=*pass.ring_sources;
        auto* failures_device=at<cugeo_geometry_cuda_cpp_wkb_failures>(scratch,failures_offset);
        // The failure summary, and for regions the output's empty-part count
        // after it: one read.
        WithEmptyParts<cugeo_geometry_cuda_cpp_wkb_failures> summary{};
        auto& failures=summary.packet;
        const uint64_t summary_bytes=region ? sizeof(summary) : sizeof(failures);
        {
            // The output buffer is provider-owned, but it is still unsafe to
            // destroy it while a failed asynchronous decode may be in flight.
            Drain decode_drain{c};
            if (!region) {
                launched(cugeo_geometry_cuda_cpp_wkb_decode_points(payload,payload_bytes,offsets,offset_width,
                             rows,at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),row_status,
                             project_xy,c->stream,&stats->kernel_launches),
                         "WKB point decode launch failed");
                geometry->points={at<double>(output,co),at<uint8_t>(output,st),at<uint8_t>(output,di),rows,identity(identity_out)};
            } else {
                launched(cugeo_geometry_cuda_cpp_wkb_decode_regions(payload,payload_bytes,offsets,offset_width,
                             rows,counts,at<double>(output,co),
                             at<uint8_t>(output,st),at<uint8_t>(output,di),at<uint8_t>(output,fa),
                             at<uint64_t>(output,row_parts),at<uint64_t>(output,part_rings),parts,
                             at<uint64_t>(output,ring_coordinates),rings,vertices,at<uint64_t>(ring_sources,0),
                             row_status,project_xy,cugeo_geometry_cuda::geometry::null_family(schema_family_mask,default_family),
                             c->stream,&stats->kernel_launches),
                         "WKB region decode launch failed");
                count_empty_parts(c,at<uint64_t>(output,part_rings),parts,empty_parts_after(failures_device),stats);
                geometry->zones={at<double>(output,co),at<uint64_t>(output,row_parts),at<uint64_t>(output,part_rings),
                    at<uint64_t>(output,ring_coordinates),at<uint8_t>(output,st),at<uint8_t>(output,fa),at<uint8_t>(output,di),
                    nullptr,nullptr,rows,parts,rings,vertices,identity(identity_out)};
            }
            launched(cugeo_geometry_cuda_cpp_wkb_summarize_failures(payload,offsets,offset_width,row_status,rows,
                         failures_device,at<uint8_t>(scratch,reduce_offset),reduce_bytes,c->stream,
                         &stats->primitive_calls),
                     "WKB failure summary failed");
            download(c,&summary,failures_device,summary_bytes);
            decode_drain.retire();
        }
        geometry->points.row_srid=per_value ? labels : nullptr;
        geometry->zones.row_srid=per_value ? labels : nullptr;
        geometry->label_storage=std::move(pass.labels);
        geometry->empty_parts=summary.empty_parts;
        stats->d2h_bytes=add(stats->d2h_bytes,summary_bytes);stats->scalar_reads=add(stats->scalar_reads,1);
        pass.failures=failures;
        return pass;
        };
        auto pass=decode(input->validity,input->validity_bit_offset,input->row_status,hex_status);
        auto reported=pass.failures;
        std::unique_ptr<Buffer> admitted;
        if (pass.failures.failed_rows && (input->flags&CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED)) {
            // The rows malformed input rejected decode again as NULL rows, so
            // the geometry and its facts are those of the column with their
            // validity cleared; a capability or CRS rejection fails that
            // decode. The caller's row_status keeps every row's own status.
            const auto rejected=pass.failures;
            const auto message=wkb::message(rejected);
            admitted=std::make_unique<Buffer>(c,mul(add(rows,31)/32,4));
            {
                Drain admit_drain{c};
                launched(cugeo_geometry_cuda_cpp_wkb_admitted_validity(input->validity,input->validity_bit_offset,
                             pass.row_status,rows,wkb::malformed_statuses(),at<uint32_t>(*admitted,0),
                             c->stream,&stats->kernel_launches),
                         "WKB admitted validity failed");
                admit_drain.retire();
            }
            pass=Pass{};
            pass=decode(at<uint8_t>(*admitted,0),0,nullptr,nullptr);
            reported=pass.failures.failed_rows ? pass.failures : rejected;
            if (!pass.failures.failed_rows && d) std::snprintf(d->message,sizeof(d->message),"%s",message.c_str());
        }
        // Mixed record SRIDs fail the column whose malformed rows read as NULL,
        // so the report describes that column.
        const bool mixed_srid=(input->flags&CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID) && pass.facts.srid_min<pass.facts.srid_max;
        if (mixed_srid) reported=pass.failures;
        if (auto* report=input->report) {
            report->row_statuses_final=1;report->first_failure_status=reported.first_status;
            report->failed_rows=reported.failed_rows;
            report->first_failure_row=reported.failed_rows ? reported.first_row : 0;
            report->first_failure_family=reported.first_family;
            wkb::report_facts(report,pass.facts,pass.facts.family_mask);
        }
        if (pass.failures.failed_rows) wkb::reject(pass.failures);
        if (mixed_srid) {
            char message[96];
            std::snprintf(message,sizeof(message),"WKB rows carry different SRIDs (%d and %d)",
                          int(pass.facts.srid_min),int(pass.facts.srid_max));
            throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED,message);
        }
        auto& geometry=pass.geometry;
        stats->retained_bytes=pin_bytes({geometry->buffer.get(),geometry->label_storage.get()});
        stats->scratch_bytes=pin_bytes({pass.scratch.get(),pass.ring_sources.get(),pass.storage_scratch.get(),
                                        hex_scratch.get(),hex_payload.get(),admitted.get()});
        stats->context_owned_device_bytes=
            c->owned-reclaimable_bytes({pass.scratch.get(),pass.ring_sources.get(),pass.storage_scratch.get(),
                                        hex_scratch.get(),hex_payload.get(),admitted.get()});
        stats->observed_peak=c->observed_residency();*out=geometry.release();
    });
}
cugeo_geometry_cuda_status geometry_info(void* context,void* resource,cugeo_geometry_cuda_geometry_info* out,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* geometry=static_cast<Geometry*>(resource);
        resolve_extraction(static_cast<Context*>(context),*geometry,d);
        out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; out->profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        out->kind=geometry->kind; out->family_mask=geometry->family_mask; out->axes_mask=geometry->axes_mask;
        out->present_family_mask=geometry->present_family_mask; out->present_axes_mask=geometry->present_axes_mask;
        out->allocation_evidence=geometry->allocation_evidence;
        out->storage_facts=(!geometry->wkb || (!geometry->import_failure && geometry->wkb->summary.empty_collection_roots()))
            ? CUGEO_GEOMETRY_CUDA_GEOMETRY_COLLECTION_ROOTS_EMPTY : 0;
        out->rows=geometry->rows; out->parts=geometry->parts; out->rings=geometry->rings;
        out->vertices=geometry->vertices; out->empty_parts=geometry->empty_parts; out->identity=geometry->identity;
        out->owned_device_bytes=pin_bytes({geometry->buffer.get(),geometry->label_storage.get(),geometry->evidence.get(),
            geometry->write_scratch.get(),geometry->compaction_source.get(),
            geometry->source_families.get(),
            geometry->image ? geometry->image->buffer.get() : nullptr,
            geometry->image ? geometry->image->scratch.get() : nullptr,
            geometry->image ? geometry->image->ring_bytes.get() : nullptr});
        out->wkb_payload_bytes = geometry->wkb ? geometry->wkb->view.payload_bytes : 0;
    });
}
cugeo_geometry_cuda_status result_borrow(void* context,void* resource,CUstream consumer,cugeo_geometry_cuda_cuda_result_view* view,void** out,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* result=static_cast<Result*>(resource); Scope scope(c);
        stream_owner(c,consumer); auto lease=std::make_unique<Lease>(c,consumer);
        Event ready; driver(cuEventRecord(ready.value,static_cast<CUstream>(c->stream))); driver(cuStreamWaitEvent(consumer,ready.value,0));
        view->kind=result->kind; view->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; view->capacity=result->capacity; view->length=result->length;
        view->validity_bitmap=result->validity_bitmap;
        view->values=result->values; view->validity=result->validity; view->counts=result->counts; view->cuda_context=c->context; view->device_ordinal=c->options.device_ordinal;
        *out=lease.release();
    });
}
cugeo_geometry_cuda_status result_borrow_region_pair_areas(
    void* context,void* resource,CUstream consumer,
    cugeo_geometry_cuda_cuda_region_pair_area_result_view* view,void** out,
    cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);auto* result=static_cast<Result*>(resource);
        Scope scope(c);
        require(result->kind==CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "wrong result export kind");
        stream_owner(c,consumer);
        auto lease=std::make_unique<Lease>(c,consumer);Event ready;
        driver(cuEventRecord(ready.value,static_cast<CUstream>(c->stream)));
        driver(cuStreamWaitEvent(consumer,ready.value,0));
        view->kind=result->kind;view->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        view->capacity=result->capacity;view->length=result->length;
        view->left_rows=static_cast<const uint64_t*>(result->values);
        view->right_rows=result->right_rows;view->area1=result->area1;
        view->area2=result->area2;view->overlap=result->overlap;
        view->area1_validity=result->area1_validity;
        view->area2_validity=result->area2_validity;
        view->overlap_validity=result->overlap_validity;
        view->cuda_context=c->context;view->device_ordinal=c->options.device_ordinal;
        *out=lease.release();
    });
}
cugeo_geometry_cuda_status result_borrow_point_region_nearest_pairs(
    void* context,void* resource,CUstream consumer,
    cugeo_geometry_cuda_cuda_point_region_nearest_result_view* view,void** out,
    cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);auto* result=static_cast<Result*>(resource);
        Scope scope(c);
        require(result->kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"wrong result export kind");
        stream_owner(c,consumer);auto lease=std::make_unique<Lease>(c,consumer);
        Event ready;driver(cuEventRecord(ready.value,static_cast<CUstream>(c->stream)));
        driver(cuStreamWaitEvent(consumer,ready.value,0));
        view->kind=result->kind;view->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        view->capacity=result->capacity;view->length=result->length;
        view->query_rows=static_cast<const uint64_t*>(result->values);
        view->target_rows=result->right_rows;view->distances=result->distance;
        view->cuda_context=c->context;view->device_ordinal=c->options.device_ordinal;
        *out=lease.release();
    });
}
cugeo_geometry_cuda_status result_borrow_point_region_knn_bound(
    void* context,void* resource,CUstream consumer,
    cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view* view,void** out,
    cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);auto* result=static_cast<Result*>(resource);
        Scope scope(c);
        require(result->kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"wrong result export kind");
        stream_owner(c,consumer);auto lease=std::make_unique<Lease>(c,consumer);
        Event ready;driver(cuEventRecord(ready.value,static_cast<CUstream>(c->stream)));
        driver(cuStreamWaitEvent(consumer,ready.value,0));
        view->kind=result->kind;view->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        view->capacity=result->capacity;view->length=result->length;
        view->query_rows=static_cast<const uint64_t*>(result->values);
        view->bounds=result->distance;
        view->cuda_context=c->context;view->device_ordinal=c->options.device_ordinal;
        *out=lease.release();
    });
}
cugeo_geometry_cuda_status result_borrow_point_region_reductions(
    void* context,void* resource,CUstream consumer,
    cugeo_geometry_cuda_cuda_point_region_reduction_result_view* view,void** out,
    cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);auto* result=static_cast<Result*>(resource);
        Scope scope(c);
        require(result->kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"wrong result export kind");
        stream_owner(c,consumer);auto lease=std::make_unique<Lease>(c,consumer);
        Event ready;driver(cuEventRecord(ready.value,static_cast<CUstream>(c->stream)));
        driver(cuStreamWaitEvent(consumer,ready.value,0));
        view->kind=result->kind;view->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        view->capacity=result->capacity;view->length=result->length;
        view->accumulator_count=result->accumulator_count;
        view->region_rows=result->region_rows;
        view->values=static_cast<const int64_t*>(result->values);
        view->valid_counts=result->valid_counts;view->validity=result->validity;
        view->cuda_context=c->context;view->device_ordinal=c->options.device_ordinal;
        *out=lease.release();
    });
}
cugeo_geometry_cuda_status result_borrow_point_region_classifications(
    void* context,void* resource,CUstream consumer,
    cugeo_geometry_cuda_cuda_point_region_classification_result_view* view,void** out,
    cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);auto* result=static_cast<Result*>(resource);
        Scope scope(c);
        require(result->kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"wrong result export kind");
        stream_owner(c,consumer);auto lease=std::make_unique<Lease>(c,consumer);
        Event ready;driver(cuEventRecord(ready.value,static_cast<CUstream>(c->stream)));
        driver(cuStreamWaitEvent(consumer,ready.value,0));
        view->kind=result->kind;view->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        view->first_point=result->first_point;view->point_count=result->length;
        view->region_count=result->region_count;
        view->match_counts=result->match_counts;
        view->first_regions=result->first_regions;
        view->multi_point_count=result->multi_point_count;
        view->multi_match_count=result->multi_match_count;
        view->multi_points=result->multi_points;
        view->multi_offsets=result->multi_offsets;
        view->multi_regions=result->multi_regions;
        view->cuda_context=c->context;view->device_ordinal=c->options.device_ordinal;
        *out=lease.release();
    });
}
cugeo_geometry_cuda_status geometry_row_states_view(void* context,void* resource,cugeo_geometry_cuda_cuda_geometry_row_state_view* view,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* geometry=static_cast<Geometry*>(resource); Scope scope(c);
        const auto *retained_states = geometry->wkb                   ? geometry->wkb->view.states
                                      : geometry->kind == CUGEO_GEOMETRY_CUDA_POINT ? geometry->points.states
                                                                      : geometry->zones.states;
        require(!geometry->rows || retained_states,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"geometry row-state storage invariant");
        const auto* states=geometry->rows ? retained_states : nullptr;
        view->kind=geometry->kind; view->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        view->encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8; view->length=geometry->rows; view->bytes=geometry->rows;
        view->states=states; view->cuda_context=c->context; view->device_ordinal=c->options.device_ordinal;
    });
}
void storage_desc(const Geometry* g,cugeo_geometry_cuda_geometry_desc& out) {
    auto span=[](auto*& pointer,uint64_t& bytes,const auto* source,uint64_t extent) {
        pointer=extent ? source : nullptr; bytes=extent;
    };
    out.kind=g->kind;
    out.flags=g->wkb && g->wkb->view.explicit_srid ? CUGEO_GEOMETRY_CUDA_GEOMETRY_STORAGE_EXPLICIT_SRID : 0;
    out.rows=g->rows; out.parts=g->parts; out.rings=g->rings; out.vertices=g->vertices;
    out.coordinate_stride_bytes = g->wkb ? 0 : 32;
    out.identity = g->identity;
    const auto* labels=g->row_labels();
    span(out.row_srid,out.row_srid_bytes,labels,
         g->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? mul(g->rows,4) : 0);
    if (g->wkb) {
        const auto &w = g->wkb->view;
        span(out.wkb_offsets, out.wkb_offsets_bytes, w.offsets, w.offsets_bytes);
        span(out.wkb_payload, out.wkb_payload_bytes, w.payload, w.payload_bytes);
        span(out.wkb_nan_points, out.wkb_nan_points_bytes, w.nan_points, w.nan_points_bytes);
        span(out.states, out.states_bytes, w.states, w.states_bytes);
        span(out.dimensions, out.dimensions_bytes, w.dimensions, w.dimensions_bytes);
        span(out.families, out.families_bytes, w.families, w.families_bytes);
    } else if (g->kind == CUGEO_GEOMETRY_CUDA_POINT) {
        require(!g->rows || (g->points.coordinates && g->points.states && g->points.dimensions),
                CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"point storage invariant");
        span(out.coordinates,out.coordinates_bytes,g->points.coordinates,mul(g->vertices,32));
        span(out.states,out.states_bytes,g->points.states,g->rows);
        span(out.dimensions,out.dimensions_bytes,g->points.dimensions,g->rows);
    } else {
        const auto& z=g->zones;
        require(z.row_parts && z.part_rings && z.ring_coordinates && (!g->rows || (z.states && z.families && z.dimensions)) &&
                    (!g->vertices || z.coordinates),CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"region storage invariant");
        span(out.coordinates,out.coordinates_bytes,z.coordinates,mul(g->vertices,32));
        span(out.states,out.states_bytes,z.states,g->rows);
        span(out.dimensions,out.dimensions_bytes,z.dimensions,g->rows);
        span(out.families,out.families_bytes,z.families,g->rows);
        span(out.row_parts,out.row_parts_bytes,z.row_parts,mul(add(g->rows,1),8));
        span(out.part_rings,out.part_rings_bytes,z.part_rings,mul(add(g->parts,1),8));
        span(out.ring_coordinates,out.ring_coordinates_bytes,z.ring_coordinates,mul(add(g->rings,1),8));
    }
}
cugeo_geometry_cuda_status geometry_storage_view(void* context,void* resource,cugeo_geometry_cuda_cuda_geometry_desc* view,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* g=static_cast<Geometry*>(resource); Scope scope(c);
        storage_desc(g,view->geometry);
        view->cuda_context=static_cast<CUcontext>(c->context); view->producer_stream=nullptr;
        view->device_ordinal=c->options.device_ordinal; view->flags=0;
        view->family_mask=g->family_mask; view->axes_mask=g->axes_mask;
    });
}
cugeo_geometry_cuda_status geometry_row_states_acquire(void* context,void*,CUstream consumer,void** out,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context);Scope scope(c);
        stream_owner(c,consumer);auto lease=std::make_unique<Lease>(c,consumer);
        Event ready;driver(cuEventRecord(ready.value,static_cast<CUstream>(c->stream)));driver(cuStreamWaitEvent(consumer,ready.value,0));
        *out=lease.release();
    });
}
// The C ABI makes release block until the consumer stream finishes
// (cuda_interop.h): the leased storage may be freed as soon as this returns
// (the lease can hold the last reference), and that free is not ordered on
// the consumer stream, so this fence cannot be replaced by an event wait. A
// consumer stream that has already finished, such as one the consumer's own
// host read completed, needs no wait.
cugeo_geometry_cuda_status lease_release(void* context,void* resource,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::LeaseRelease);
        auto* c=static_cast<Context*>(context); auto* lease=static_cast<Lease*>(resource); Scope scope(c);
        stream_owner(c,lease->consumer);
        if (cuStreamQuery(lease->consumer)!=CUDA_SUCCESS) driver(cuStreamSynchronize(lease->consumer));
        delete lease;
    });
}
void* cancel_create() noexcept { return cugeo_geometry_cuda_rt_cancel_create(); }
void cancel_request(void* token) noexcept { cugeo_geometry_cuda_rt_cancel_request(static_cast<cugeo_geometry_cuda_rt_cancel_token*>(token)); }
void cancel_destroy(void* token) noexcept { cugeo_geometry_cuda_rt_cancel_release(static_cast<cugeo_geometry_cuda_rt_cancel_token*>(token)); }
uint64_t cancel_progress(void* token) noexcept { return cugeo_geometry_cuda_rt_cancel_progress(static_cast<cugeo_geometry_cuda_rt_cancel_token*>(token)); }
cugeo_geometry_cuda_status host_reserve(void* context,uint64_t bytes,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] { auto* c=static_cast<Context*>(context);
        c->reserve_host(bytes,"asynchronous request staging exceeds host budget"); });
}
void host_release(void* context,uint64_t bytes) noexcept { static_cast<Context*>(context)->release_host(bytes); }
cugeo_geometry_cuda_status memory_info(void* context,cugeo_geometry_cuda_memory_info* out,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] { auto* c=static_cast<Context*>(context);
        out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; out->device_ordinal=c->options.device_ordinal;
        out->owned_device_bytes=c->owned; out->owned_device_peak_bytes=c->owned_peak; out->owned_device_limit=c->options.owned_device_bytes;
        out->host_reserved_bytes=c->host_reserved; out->host_reserved_peak_bytes=c->host_peak; out->host_limit=c->options.host_output_bytes;
        out->host_kept_bytes=c->mirror_free_bytes;
        out->global_residency_bytes=runtime::latest_residency(c->options.device_ordinal);
         });
}
const cugeo_geometry_cuda_provider_table provider={sizeof(cugeo_geometry_cuda_provider_table),CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP,0,"cuda_cpp",
    context_create,context_destroy,resource_destroy,geometry_upload,index_prepare,evaluate_pairs,result_info,result_copy,context_identity,
    result_borrow,lease_release,cancel_create,cancel_request,cancel_destroy,cancel_progress,host_reserve,host_release,memory_info,evaluate_point_region,evaluate_pairing,index_info,execute_prepared,cursor_create,cursor_destroy,cursor_next,evaluate_dwithin_pairs,geometry_info,geometry_row_states_view,geometry_row_states_acquire,geometry_decode_wkb,filter_literal_region_intersects,index_prepare_selected,
    point_metric_cursor_create,point_metric_cursor_destroy,point_metric_cursor_next,
    gather_point_coordinates_device,
    point_pair_metric_cursor_create,point_pair_metric_cursor_destroy,point_pair_metric_cursor_next,
    region_pair_cursor_create,region_pair_cursor_destroy,region_pair_cursor_next,
    measure_region_pair_areas_device,result_copy_region_pair_areas,result_borrow_region_pair_areas,
    grouped_point_hull_areas_device,
    point_region_nearest_cursor_create,point_region_nearest_cursor_destroy,
    point_region_nearest_cursor_next,
    result_copy_point_region_nearest_pairs,
    result_borrow_point_region_nearest_pairs,
    point_region_nearest_cursor_create_selected_device,
    point_region_knn_bound_cursor_create,
    point_region_knn_bound_cursor_destroy,
    point_region_knn_bound_cursor_next,
    result_copy_point_region_knn_bound,
    result_borrow_point_region_knn_bound,
    reduce_prepared_point_regions,result_copy_point_region_reductions,
    result_borrow_point_region_reductions,
    count_scalar_region_points,
    classify_prepared_point_regions,
    result_borrow_point_region_classifications,
    evaluate_scalar_region_points,
    region_selection_create_device,
    grouped_point_hull_vertices_device,
    geometry_gather_device,
    geometry_storage_view,
    cursor_point_order,
    geometry_fill,
    point_grid_prepare,point_grid_destroy,
    point_dwithin_join_cursor_create,point_dwithin_join_cursor_destroy,
    point_dwithin_join_cursor_next,
    geometry_import_arrow,
    geometry_decode_wkt,
    geometry_decode_shapefile,
    geometry_export_arrow,
    geometry_decode_wkb_host,
    geometry_decode_flatgeobuf,
    decimal_parse_binary64,
    csv_structure,
    geometry_decode_geojson,
    geojson_frame,
    geometry_wkb_states,
    geometry_measure_device,
    geometry_derive_device,
    measure_distance_pairs_device,
    geometry_overlay_device,
    evaluate_pairing_device,
    evaluate_region_pairs_device,
    stream_failure_status,
    geometry_decode_filegdb,
    geometry_construct_device,
    geometry_make_valid_device,
    geometry_collection_extract_device,
    evaluate_selected_region_pairs_device,
    geometry_relabel_device,
    geometry_union_groups_device,
    geometry_to_geography_device,
    evaluate_selected_relate_device,
    geometry_collect_groups_device,
    geometry_make_line_device};
}
extern "C" const cugeo_geometry_cuda_provider_table* cugeo_geometry_cuda_cpp_provider_factory() { return &cugeo_geometry_cuda::cuda_cpp::provider; }
