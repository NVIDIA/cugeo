// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "../../src/providers/provider.h"
#include "cugeo_geometry_cuda_test_support/lease.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>

// This executable links the real public envelope against two private host test
// providers. It checks dispatch, allocator ownership and the SDK's lease
// cleanups against FakeLeases without a CUDA device.
namespace {
struct State { unsigned provider; };
struct Resource { unsigned provider,kind; uint64_t rows; };
unsigned selected=0,dispatches=0,region_filters=0,selected_preparations=0,info_dispatches=0,info_variant=0,row_dispatches=0,row_variant=0,reduction_dispatches=0,reduction_borrow_variant=0;
bool callback_available=true;
// The status every borrow and acquire entry returns after publishing its lease.
cugeo_geometry_cuda_status borrow_failure=CUGEO_GEOMETRY_CUDA_SUCCESS;
// Region-pair-area and classification entries publish a view with a nonzero
// reserved word, which the SDK rejects.
bool reserved_view=false;
uint32_t pairs_kind=CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS;
cugeo::geometry::cuda::test_support::FakeLeases leases(16);
unsigned destroyed[2]={},contexts_destroyed[2]={};
State* created[2]={};
uint8_t row_states[7]={CUGEO_GEOMETRY_CUDA_NULL,CUGEO_GEOMETRY_CUDA_EMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NULL,CUGEO_GEOMETRY_CUDA_EMPTY,CUGEO_GEOMETRY_CUDA_NONEMPTY,CUGEO_GEOMETRY_CUDA_NULL};
void expect_impl(bool value,int line) { if (!value) { std::cerr<<"failed line "<<line<<'\n'; std::abort(); } }
#define expect(value) expect_impl((value),__LINE__)
cugeo_geometry_cuda_status create(const cugeo_geometry_cuda_context_options*,void** out,cugeo_geometry_cuda_diagnostic*) { *out=created[selected]=new State{selected}; return 0; }
void destroy_context(void* state) { auto* s=static_cast<State*>(state); ++contexts_destroyed[s->provider]; delete s; }
void destroy_a(void* context,uint32_t,void* resource) {
    auto* state=static_cast<State*>(context); auto* r=static_cast<Resource*>(resource);
    expect(state->provider==0 && r->provider==0); ++destroyed[0]; delete r;
}
void destroy_b(void* context,uint32_t,void* resource) {
    auto* state=static_cast<State*>(context); auto* r=static_cast<Resource*>(resource);
    expect(state->provider==1 && r->provider==1); ++destroyed[1]; delete r;
}
cugeo_geometry_cuda_status geometry(void* context,const cugeo_geometry_cuda_geometry_desc* desc,void** out,cugeo_geometry_cuda_diagnostic*) {
    *out=new Resource{static_cast<State*>(context)->provider,desc->kind,desc->rows}; return 0;
}
cugeo_geometry_cuda_status geometry_decode_wkb(void* context,const cugeo_geometry_cuda_cuda_wkb_column_desc* desc,void** out,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) {
    *out=new Resource{static_cast<State*>(context)->provider,desc->kind,desc->rows}; return 0;
}
bool identity_fails=false;
cugeo_geometry_cuda_status context_identity(void* context,void** out,int32_t* ordinal,cugeo_geometry_cuda_diagnostic*) {
    if (identity_fails) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    *out=context; *ordinal=3; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
// While set, every host allocation of this executable fails.
bool allocations_fail=false;
// A failing row-state acquire sets allocations_fail to this as it returns.
bool fail_allocations_after_entry=false;
// While set, host allocations fail from the return of the row-state view
// entry until the row-state acquire entry starts.
bool fail_allocations_until_entry=false;
unsigned row_acquires=0;
cugeo_geometry_cuda_status row_states_view(void* context,void* resource,cugeo_geometry_cuda_cuda_geometry_row_state_view* out,cugeo_geometry_cuda_diagnostic*) {
    ++row_dispatches;
    auto* geometry=static_cast<Resource*>(resource);
    out->kind=geometry->kind; out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; out->encoding=CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8;
    out->length=out->bytes=geometry->rows; out->states=geometry->rows ? row_states : nullptr;
    out->cuda_context=reinterpret_cast<CUcontext>(context); out->device_ordinal=3;
    switch (row_variant) {
      case 1: out->struct_size=0; break;
      case 2: out->struct_size=sizeof(*out)-1; break;
      case 3: out->provider=99; break;
      case 4: out->kind=CUGEO_GEOMETRY_CUDA_REGION; break;
      case 5: out->encoding=99; break;
      case 6: ++out->length; break;
      case 7: ++out->bytes; break;
      case 8: out->states=nullptr; break;
      case 9: out->cuda_context=nullptr; break;
      case 10: ++out->device_ordinal; break;
      case 11: out->reserved0=1; break;
      case 12: out->reserved1=1; break;
      case 13: out->reserved[0]=1; break;
    }
    allocations_fail=fail_allocations_until_entry;
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
// A failing entry and a failing release each record their status in the
// diagnostic they are given.
cugeo_geometry_cuda_status row_states_acquire(void* context,void*,CUstream consumer,void** lease,cugeo_geometry_cuda_diagnostic* d) {
    ++row_acquires;if (fail_allocations_until_entry) allocations_fail=false;
    if (consumer==reinterpret_cast<CUstream>(0x20)) return CUGEO_GEOMETRY_CUDA_WRONG_OWNER;
    *lease=leases.acquire(context);if (borrow_failure&&d) d->status=borrow_failure;
    if (borrow_failure) allocations_fail=fail_allocations_after_entry;
    return borrow_failure;
}
cugeo_geometry_cuda_status geometry_storage_view(void* context,void* resource,cugeo_geometry_cuda_cuda_geometry_desc* out,cugeo_geometry_cuda_diagnostic*) {
    auto* geometry=static_cast<Resource*>(resource);out->geometry.kind=geometry->kind;out->geometry.rows=geometry->rows;
    out->cuda_context=reinterpret_cast<CUcontext>(context);out->device_ordinal=3;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
// Resources and contexts host-double-a had destroyed when a lease was last
// released successfully.
unsigned destroyed_at_release=0,contexts_destroyed_at_release=0;
cugeo_geometry_cuda_status lease_release(void* context,void* lease,cugeo_geometry_cuda_diagnostic* d) {
    const cugeo_geometry_cuda_status status=leases.release(context,lease);
    if (status&&d) d->status=status;
    if (status==CUGEO_GEOMETRY_CUDA_SUCCESS) { destroyed_at_release=destroyed[0];contexts_destroyed_at_release=contexts_destroyed[0]; }
    return status;
}
cugeo_geometry_cuda_status memory_info(void* context,cugeo_geometry_cuda_memory_info* out,cugeo_geometry_cuda_diagnostic*) {
    out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;out->device_ordinal=3;
    out->owned_device_bytes=4096;out->host_reserved_bytes=out->host_reserved_peak_bytes=leases.reserved_bytes(context);out->host_limit=1024;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
unsigned index_preparations=0;
cugeo_geometry_cuda_status index(void* context,void*,const cugeo_geometry_cuda_group_keys*,void** out,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) {
    ++index_preparations; *out=new Resource{static_cast<State*>(context)->provider,0,0}; return 0;
}
cugeo_geometry_cuda_status pairs(void* context,void*,void*,const cugeo_geometry_cuda_pairs_request*,void*,void** out,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) {
    ++dispatches; *out=new Resource{static_cast<State*>(context)->provider,pairs_kind,7}; return 0;
}
cugeo_geometry_cuda_status region_filter(void* context,void*,void*,const cugeo_geometry_cuda_literal_region_intersects_request* request,void** out,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) {
    ++region_filters; *out=new Resource{static_cast<State*>(context)->provider,CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS,request->row_count}; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status selected_index(void* context,void* regions,void* selection,const cugeo_geometry_cuda_group_keys*,void** out,cugeo_geometry_cuda_selected_index_telemetry* telemetry,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic*) {
    ++selected_preparations;auto* source=static_cast<Resource*>(regions);auto* mask=static_cast<Resource*>(selection);
    expect(source->rows==mask->rows);*out=new Resource{static_cast<State*>(context)->provider,0,source->rows};
    telemetry->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;telemetry->input_rows=telemetry->selected_rows=source->rows;
    telemetry->retained_index_bytes=4096;telemetry->index_preparation_count=1;
    stats->output_count=source->rows;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status result_info(void*,void* resource,cugeo_geometry_cuda_result_info* out,cugeo_geometry_cuda_diagnostic*) {
    auto* result=static_cast<Resource*>(resource);out->kind=result->kind;out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    out->capacity=out->length=result->rows;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status result_borrow(void* context,void* resource,CUstream,cugeo_geometry_cuda_cuda_result_view* out,void** lease,cugeo_geometry_cuda_diagnostic*) {
    auto* result=static_cast<Resource*>(resource);*lease=leases.acquire(context);
    out->kind=result->kind;out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;out->capacity=out->length=result->rows;
    out->values=row_states;out->validity=row_states;out->counts=reinterpret_cast<const int64_t*>(0x5000);
    out->cuda_context=reinterpret_cast<CUcontext>(context);out->device_ordinal=3;return borrow_failure;
}
cugeo_geometry_cuda_status reduce_point_regions(void* context,void*,void*,const cugeo_geometry_cuda_cuda_point_region_reduction_desc*,void*,void** out,cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) {
    ++reduction_dispatches;*out=new Resource{static_cast<State*>(context)->provider,CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS,7};
    telemetry->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;telemetry->region_count=7;telemetry->accumulator_count=1;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status borrow_point_region_reductions(void* context,void*,CUstream,cugeo_geometry_cuda_cuda_point_region_reduction_result_view* out,void** lease,cugeo_geometry_cuda_diagnostic*) {
    *lease=leases.acquire(context);
    out->kind=CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS;out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    out->capacity=out->length=7;out->accumulator_count=1;out->region_rows=reinterpret_cast<const uint64_t*>(0x1000);
    out->values=reinterpret_cast<const int64_t*>(0x2000);out->valid_counts=reinterpret_cast<const uint64_t*>(0x3000);
    out->validity=reinterpret_cast<const uint8_t*>(0x4000);out->cuda_context=reinterpret_cast<CUcontext>(context);out->device_ordinal=3;
    if (reduction_borrow_variant==1) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    if (reduction_borrow_variant==2) out->reserved[0]=1;
    if (reduction_borrow_variant==3) out->accumulator_count=CUGEO_GEOMETRY_CUDA_POINT_REGION_MAX_ACCUMULATORS+1;
    if (reduction_borrow_variant==4) { out->capacity=out->length=UINT64_MAX;out->accumulator_count=2; }
    return borrow_failure;
}
cugeo_geometry_cuda_status borrow_region_pair_areas(void* context,void* resource,CUstream,cugeo_geometry_cuda_cuda_region_pair_area_result_view* out,void** lease,cugeo_geometry_cuda_diagnostic*) {
    *lease=leases.acquire(context);auto* result=static_cast<Resource*>(resource);
    out->kind=CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS;out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;out->capacity=out->length=result->rows;
    out->left_rows=out->right_rows=reinterpret_cast<const uint64_t*>(0x1000);out->area1=out->area2=out->overlap=reinterpret_cast<const double*>(0x2000);
    out->area1_validity=out->area2_validity=out->overlap_validity=row_states;
    out->cuda_context=reinterpret_cast<CUcontext>(context);out->device_ordinal=3;out->reserved[0]=reserved_view;return borrow_failure;
}
cugeo_geometry_cuda_status borrow_classifications(void* context,void* resource,CUstream,cugeo_geometry_cuda_cuda_point_region_classification_result_view* out,void** lease,cugeo_geometry_cuda_diagnostic*) {
    *lease=leases.acquire(context);
    out->kind=CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS;out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;out->point_count=static_cast<Resource*>(resource)->rows;
    out->match_counts=reinterpret_cast<const uint32_t*>(0x1000);out->first_regions=reinterpret_cast<const uint64_t*>(0x2000);
    out->cuda_context=reinterpret_cast<CUcontext>(context);out->device_ordinal=3;out->reserved[0]=reserved_view;return borrow_failure;
}
// Fixed-k nearest and KNN bound cursors that finish in one page, and their
// result-view borrows. view_variant selects a provider failure that publishes
// no lease (kFailUnpublished), a context_identity failure (kIdentityFails), or
// one malformed view field after the lease is published.
constexpr unsigned kFailUnpublished=1,kIdentityFails=2,kViewVariants=12;
unsigned view_variant=0;
char cancel_token;
cugeo_geometry_cuda_status host_reserve(void*,uint64_t,cugeo_geometry_cuda_diagnostic*) { return CUGEO_GEOMETRY_CUDA_SUCCESS; }
void host_release(void*,uint64_t) {}
void* cancel_create() { return &cancel_token; }
void cancel_ignore(void*) {}
uint64_t cancel_progress(void*) { return 0; }
template<class Telemetry> void cursor_destroy(void*,void* cursor) { delete static_cast<Telemetry*>(cursor); }
cugeo_geometry_cuda_status nearest_create(void*,void*,void*,const cugeo_geometry_cuda_point_region_nearest_request* request,void*,void** out,uint32_t* phase,cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* initial,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) {
    initial->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;initial->distance_mode=request->distance_mode;initial->first_query=request->first_query;
    initial->query_count=request->query_count;initial->k=request->k;initial->index_preparation_count=initial->index_reuse_count=1;
    *out=new cugeo_geometry_cuda_point_region_nearest_cursor_telemetry(*initial);*phase=CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status nearest_next(void* context,void* cursor,uint64_t,void** out,uint32_t* phase,cugeo_geometry_cuda_point_region_nearest_cursor_telemetry* delta,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic*) {
    *delta=*static_cast<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*>(cursor);
    delta->completed_query_rows=delta->query_count;delta->emitted_pairs=stats->output_count=delta->query_count*delta->k;
    *out=new Resource{static_cast<State*>(context)->provider,CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS,delta->emitted_pairs};
    *phase=CUGEO_GEOMETRY_CUDA_CURSOR_DONE;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status knn_bound_create(void*,void*,void*,const cugeo_geometry_cuda_point_region_knn_bound_request* request,const cugeo_geometry_cuda_cuda_row_selection_desc*,void*,void** out,uint32_t* phase,cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry* initial,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic*) {
    initial->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;initial->distance_mode=request->distance_mode;initial->aggregate=request->aggregate;
    initial->direction=request->direction;initial->first_query=request->first_query;initial->query_count=initial->admitted_page_rows=request->query_count;
    initial->k=request->k;initial->index_preparation_count=initial->index_reuse_count=1;stats->reused_index=1;
    *out=new cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry(*initial);*phase=CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status knn_bound_next(void* context,void* cursor,uint64_t,void** out,uint32_t* phase,cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry* delta,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic*) {
    *delta=*static_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry*>(cursor);
    delta->completed_query_rows=delta->finite_certificates=stats->output_count=delta->query_count;delta->certificate_pages=stats->kernel_launches=1;
    *out=new Resource{static_cast<State*>(context)->provider,CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND,delta->query_count};
    *phase=CUGEO_GEOMETRY_CUDA_CURSOR_DONE;return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
template<class View> cugeo_geometry_cuda_status publish_view(void* context,void* resource,View* out,void** lease) {
    if (view_variant==kFailUnpublished) return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    auto* result=static_cast<Resource*>(resource);*lease=leases.acquire(context);
    out->kind=result->kind;out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;out->capacity=out->length=result->rows;
    out->query_rows=reinterpret_cast<const uint64_t*>(0x1000);out->cuda_context=reinterpret_cast<CUcontext>(context);out->device_ordinal=3;
    switch (view_variant) {
      case 3: out->struct_size=0; break;
      case 4: out->struct_size=sizeof(*out)-1; break;
      case 5: out->kind=CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS; break;
      case 6: out->provider=99; break;
      case 7: out->length=out->capacity+1; break;
      case 8: out->cuda_context=nullptr; break;
      case 9: ++out->device_ordinal; break;
      case 10: out->reserved0=1; break;
      case 11: out->reserved[3]=1; break;
      case 12: out->query_rows=nullptr; break;
    }
    return borrow_failure;
}
cugeo_geometry_cuda_status borrow_nearest(void* context,void* resource,CUstream,cugeo_geometry_cuda_cuda_point_region_nearest_result_view* out,void** lease,cugeo_geometry_cuda_diagnostic*) {
    out->target_rows=reinterpret_cast<const uint64_t*>(0x2000);out->distances=reinterpret_cast<const double*>(0x3000);
    return publish_view(context,resource,out,lease);
}
cugeo_geometry_cuda_status borrow_knn_bound(void* context,void* resource,CUstream,cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view* out,void** lease,cugeo_geometry_cuda_diagnostic*) {
    out->bounds=reinterpret_cast<const double*>(0x2000);
    return publish_view(context,resource,out,lease);
}
cugeo_geometry_cuda_status geometry_info(void*,void* resource,cugeo_geometry_cuda_geometry_info* out,cugeo_geometry_cuda_diagnostic*) {
    ++info_dispatches;
    auto* geometry=static_cast<Resource*>(resource);
    out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; out->profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    out->kind=geometry->kind; out->family_mask=geometry->kind==CUGEO_GEOMETRY_CUDA_POINT ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON; out->axes_mask=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
    out->allocation_evidence=CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN;
    out->rows=geometry->rows; out->parts=geometry->kind==CUGEO_GEOMETRY_CUDA_REGION ? 1 : 0;
    out->rings=geometry->kind==CUGEO_GEOMETRY_CUDA_REGION ? 1 : 0; out->vertices=out->rows;
    out->identity.hi=out->identity.assurance_hi=geometry->provider+11;
    out->identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    out->owned_device_bytes=geometry->provider+4096;
    switch (info_variant) {
      case 1: out->struct_size=0; break;
      case 2: out->struct_size=sizeof(*out)-1; break;
      case 3: out->provider=99; break;
      case 4: out->profile=99; break;
      case 5: out->kind=CUGEO_GEOMETRY_CUDA_REGION; break;
      case 6: ++out->rows; break;
      case 7: out->family_mask=0; break;
      case 8: out->axes_mask=0; break;
      case 9: out->allocation_evidence=99; break;
      case 10: out->identity.assurance=CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID+1; break;
      case 11: out->reserved[0]=1; break;
      case 12: out->identity.hi=out->identity.lo=out->identity.assurance_hi=out->identity.assurance_lo=0; break;
      case 13: out->storage_facts=2; break;
    }
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_provider_table table(unsigned which) {
    cugeo_geometry_cuda_provider_table p{}; p.struct_size=sizeof(p); p.provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    p.name=which ? "host-double-b" : "host-double-a"; p.context_create=create; p.context_destroy=destroy_context;
    p.resource_destroy=which ? destroy_b : destroy_a; p.geometry_upload=geometry; p.index_prepare=index; p.evaluate_pairs=pairs;
    p.result_info=result_info;p.context_identity=context_identity; p.result_borrow=result_borrow;p.lease_release=lease_release;p.memory_info=memory_info;
    p.geometry_info=geometry_info;p.geometry_row_states_view=row_states_view;p.geometry_row_states_acquire=row_states_acquire;
    p.geometry_decode_wkb=geometry_decode_wkb;p.filter_literal_region_intersects=region_filter;p.index_prepare_selected=selected_index;
    p.reduce_prepared_point_regions=reduce_point_regions;p.result_borrow_point_region_reductions=borrow_point_region_reductions;
    p.geometry_storage_view=geometry_storage_view;p.result_borrow_region_pair_areas=borrow_region_pair_areas;
    p.result_borrow_point_region_nearest_pairs=borrow_nearest;p.result_borrow_point_region_knn_bound=borrow_knn_bound;
    p.result_borrow_point_region_classifications=borrow_classifications;return p;
}
const auto a=table(0),b=table(1);
const auto unavailable=[] {auto value=table(0);value.geometry_row_states_view=nullptr;value.geometry_row_states_acquire=nullptr;return value;}();
const auto cursors=[] {
    auto value=table(0);value.host_reserve=host_reserve;value.host_release=host_release;
    value.cancel_create=cancel_create;value.cancel_request=value.cancel_destroy=cancel_ignore;value.cancel_progress=cancel_progress;
    value.point_region_nearest_cursor_create=nearest_create;value.point_region_nearest_cursor_next=nearest_next;
    value.point_region_nearest_cursor_destroy=cursor_destroy<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>;
    value.result_borrow_point_region_nearest_pairs=borrow_nearest;
    value.point_region_knn_bound_cursor_create=knn_bound_create;value.point_region_knn_bound_cursor_next=knn_bound_next;
    value.point_region_knn_bound_cursor_destroy=cursor_destroy<cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>;
    value.result_borrow_point_region_knn_bound=borrow_knn_bound;return value;
}();
bool cursor_callbacks=false;
// Pair cursors whose cancellation token cannot be allocated: cancel_create
// returns null, as the CUDA provider's does when host memory runs out.
uint64_t pair_cursor_host_reserved=0,pair_cursor_reservations=0;unsigned pair_cursor_creates=0;
cugeo_geometry_cuda_status pair_host_reserve(void*,uint64_t bytes,cugeo_geometry_cuda_diagnostic*) { pair_cursor_host_reserved+=bytes;++pair_cursor_reservations;return CUGEO_GEOMETRY_CUDA_SUCCESS; }
void pair_host_release(void*,uint64_t bytes) { expect(bytes<=pair_cursor_host_reserved);pair_cursor_host_reserved-=bytes; }
void* cancel_create_fails() { return nullptr; }
cugeo_geometry_cuda_status pair_cursor_create(void*,void*,void*,const cugeo_geometry_cuda_prepared_request*,void*,void**,uint32_t*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) { ++pair_cursor_creates;return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
cugeo_geometry_cuda_status pair_cursor_next(void*,void*,uint64_t,void**,uint32_t*,cugeo_geometry_cuda_stats*,cugeo_geometry_cuda_diagnostic*) { return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
void pair_cursor_destroy(void*,void*) {}
const auto pair_cursors=[] {
    auto value=table(0);value.host_reserve=pair_host_reserve;value.host_release=pair_host_release;
    value.cancel_create=cancel_create_fails;value.cancel_request=value.cancel_destroy=cancel_ignore;value.cancel_progress=cancel_progress;
    value.cursor_create=pair_cursor_create;value.cursor_next=pair_cursor_next;value.cursor_destroy=pair_cursor_destroy;return value;
}();
bool pair_cursor_callbacks=false;
}
extern "C" const cugeo_geometry_cuda_provider_table* cugeo_geometry_cuda_cpp_provider_factory() { return !callback_available ? &unavailable : cursor_callbacks ? &cursors : pair_cursor_callbacks ? &pair_cursors : selected ? &b : &a; }
extern "C" const char* cugeo_geometry_cuda_rt_backend_contract_json() { return "{}"; }
void* operator new(std::size_t bytes) {
    if (allocations_fail) throw std::bad_alloc();
    if (void* p=std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p,std::size_t) noexcept { std::free(p); }
using cugeo::geometry::cuda::test_support::memory;
// Each malformed borrow fails without publishing a view or lease, and the SDK
// releases every lease the provider published exactly once.
template<class View,class Borrow> void borrow_cleanups(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_result* result,Borrow borrow) {
    for (view_variant=1;view_variant<=kViewVariants;++view_variant) {
        identity_fails=view_variant==kIdentityFails;const auto released=leases.released();
        View view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(View);view.length=999;cugeo_geometry_cuda_device_lease* lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
        expect(borrow(result,reinterpret_cast<CUstream>(0x10),&view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!lease&&view.length==999);
        if (view_variant!=kFailUnpublished) expect(leases.released()!=released);
        expect(!leases.refused()&&!leases.live()&&!memory(context).host_reserved_bytes);
    }
    view_variant=0;identity_fails=false;
}
void nearest_and_knn_bound_leases(const cugeo_geometry_cuda_context_options& options) {
    selected=0;cursor_callbacks=true;cugeo_geometry_cuda_context* context=nullptr;expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);cursor_callbacks=false;
    cugeo_geometry_cuda_geometry_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);input.kind=CUGEO_GEOMETRY_CUDA_POINT;input.rows=7;
    cugeo_geometry_cuda_geometry *points=nullptr,*regions=nullptr;expect(cugeo_geometry_cuda_geometry_upload(context,&input,&points,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    input.kind=CUGEO_GEOMETRY_CUDA_REGION;expect(cugeo_geometry_cuda_geometry_upload(context,&input,&regions,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_group_keys keys=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_group_keys);keys.form=CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;keys.rows=7;cugeo_geometry_cuda_index* index=nullptr;
    expect(cugeo_geometry_cuda_index_prepare(context,regions,&keys,&index,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_point_region_nearest_request nearest=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_nearest_request);
    nearest.distance_mode=CUGEO_GEOMETRY_CUDA_KNN_PLANAR;nearest.query_count=7;nearest.k=1;
    cugeo_geometry_cuda_point_region_nearest_cursor* nearest_cursor=nullptr;cugeo_geometry_cuda_result* pairs=nullptr;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(context,points,index,&nearest,&nearest_cursor,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(nearest_cursor,7,&pairs,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&pairs);
    cugeo_geometry_cuda_point_region_nearest_cursor_release(nearest_cursor);
    cugeo_geometry_cuda_point_region_knn_bound_request bound=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_knn_bound_request);
    bound.distance_mode=CUGEO_GEOMETRY_CUDA_KNN_PLANAR;bound.aggregate=CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG;bound.direction=CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER;bound.query_count=7;bound.k=1;
    cugeo_geometry_cuda_point_region_knn_bound_cursor* bound_cursor=nullptr;cugeo_geometry_cuda_result* bounds=nullptr;
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(context,points,index,&bound,&bound_cursor,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(bound_cursor,7,&bounds,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&bounds);
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(bound_cursor);
    borrow_cleanups<cugeo_geometry_cuda_cuda_point_region_nearest_result_view>(context,pairs,cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device);
    borrow_cleanups<cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view>(context,bounds,cugeo_geometry_cuda_result_borrow_point_region_knn_bound_device);
    const auto consumer=reinterpret_cast<CUstream>(0x10);
    cugeo_geometry_cuda_cuda_point_region_nearest_result_view pair_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_nearest_result_view);
    cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view bound_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view);
    cugeo_geometry_cuda_device_lease *pair_lease=nullptr,*bound_lease=nullptr;
    expect(cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device(pairs,consumer,&pair_view,&pair_lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&pair_lease&&pair_view.length==7);
    expect(cugeo_geometry_cuda_result_borrow_point_region_knn_bound_device(bounds,consumer,&bound_view,&bound_lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&bound_lease&&bound_view.length==7);
    expect(leases.live()==2&&memory(context).host_reserved_bytes==32);
    const auto resources=destroyed[0],contexts=contexts_destroyed[0];
    cugeo_geometry_cuda_result_release(pairs);cugeo_geometry_cuda_result_release(bounds);cugeo_geometry_cuda_index_release(index);
    cugeo_geometry_cuda_geometry_release(points);cugeo_geometry_cuda_geometry_release(regions);cugeo_geometry_cuda_context_release(context);
    expect(cugeo_geometry_cuda_device_lease_release(pair_lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&cugeo_geometry_cuda_device_lease_release(bound_lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    expect(!leases.refused()&&!leases.live());
    expect(destroyed[0]==resources+5&&contexts_destroyed[0]==contexts+1);
}
// Each published view carries what the fake entry published for a 7-row
// handle of host-double-a's context `cuda`, mapped to the public fields.
const void* const kCounts=reinterpret_cast<const void*>(0x5000);
template<class View> bool placed(const View& v,CUcontext cuda) {
    return v.provider==CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP&&v.cuda_context==cuda&&v.device_ordinal==3;
}
template<class View> bool sized(const View& v,uint32_t kind,CUcontext cuda) {
    return placed(v,cuda)&&v.kind==kind&&v.capacity==7&&v.length==7;
}
bool published(const cugeo_geometry_cuda_cuda_geometry_row_state_view& v,CUcontext cuda) {
    return placed(v,cuda)&&v.kind==CUGEO_GEOMETRY_CUDA_POINT&&v.encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8&&v.length==7&&v.bytes==7&&v.states==row_states;
}
bool published(const cugeo_geometry_cuda_cuda_geometry_desc& v,CUcontext cuda) {
    return v.geometry.kind==CUGEO_GEOMETRY_CUDA_POINT&&v.geometry.rows==7&&v.cuda_context==cuda&&v.device_ordinal==3;
}
bool published(const cugeo_geometry_cuda_cuda_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS,cuda)&&v.values==row_states&&v.validity==row_states&&v.counts==kCounts;
}
bool published(const cugeo_geometry_cuda_cuda_row_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_PAIRS,cuda)&&v.left_rows==static_cast<const void*>(row_states)&&v.right_rows==kCounts;
}
bool published(const cugeo_geometry_cuda_cuda_point_metric_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS,cuda)&&v.source_rows==static_cast<const void*>(row_states)&&v.distances==kCounts;
}
bool published(const cugeo_geometry_cuda_cuda_point_pair_metric_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS,cuda)&&v.source_rows==static_cast<const void*>(row_states)&&v.distances==kCounts&&v.validity==row_states;
}
bool published(const cugeo_geometry_cuda_cuda_point_coordinate_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES,cuda)&&v.x==static_cast<const void*>(row_states)&&v.y==kCounts&&v.validity==row_states;
}
bool published(const cugeo_geometry_cuda_cuda_grouped_point_hull_area_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS,cuda)&&v.areas==static_cast<const void*>(row_states)&&v.validity==row_states;
}
bool published(const cugeo_geometry_cuda_cuda_region_pair_area_result_view& v,CUcontext cuda) {
    const void* rows=reinterpret_cast<const void*>(0x1000);const void* areas=reinterpret_cast<const void*>(0x2000);
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS,cuda)&&v.left_rows==rows&&v.right_rows==rows&&v.area1==areas&&v.area2==areas&&v.overlap==areas&&
        v.area1_validity==row_states&&v.area2_validity==row_states&&v.overlap_validity==row_states;
}
bool published(const cugeo_geometry_cuda_cuda_point_region_nearest_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS,cuda)&&v.query_rows==reinterpret_cast<const uint64_t*>(0x1000)&&
        v.target_rows==reinterpret_cast<const uint64_t*>(0x2000)&&v.distances==reinterpret_cast<const double*>(0x3000);
}
bool published(const cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND,cuda)&&v.query_rows==reinterpret_cast<const uint64_t*>(0x1000)&&v.bounds==reinterpret_cast<const double*>(0x2000);
}
bool published(const cugeo_geometry_cuda_cuda_point_region_reduction_result_view& v,CUcontext cuda) {
    return sized(v,CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS,cuda)&&v.accumulator_count==1&&v.region_rows==reinterpret_cast<const uint64_t*>(0x1000)&&
        v.values==reinterpret_cast<const int64_t*>(0x2000)&&v.valid_counts==reinterpret_cast<const uint64_t*>(0x3000)&&v.validity==reinterpret_cast<const uint8_t*>(0x4000);
}
bool published(const cugeo_geometry_cuda_cuda_point_region_classification_result_view& v,CUcontext cuda) {
    return placed(v,cuda)&&v.kind==CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS&&v.point_count==7&&!v.multi_point_count&&
        v.match_counts==reinterpret_cast<const uint32_t*>(0x1000)&&v.first_regions==reinterpret_cast<const uint64_t*>(0x2000);
}
// The provider.h rule for a borrow or acquire entry that publishes its private
// lease and then fails: the public borrow returns the entry's status and
// publishes neither its view nor a lease, and the SDK releases that private
// lease exactly once. The successful borrow, into a view whose struct_size
// declares a zeroed 8-byte extension, publishes the entry's view and one lease
// the caller releases, keeps struct_size and leaves the extension zero.
// Returns false, naming the entry, when the failed borrow broke the rule.
template<class Handle,class View> bool borrow_retires_failed_lease(const char* entry,cugeo_geometry_cuda_context* context,Handle* handle,
        cugeo_geometry_cuda_status (*borrow)(Handle*,CUstream,View*,cugeo_geometry_cuda_device_lease**,cugeo_geometry_cuda_diagnostic*)) {
    const auto consumer=reinterpret_cast<CUstream>(0x10);
    View view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(View);unsigned char untouched[sizeof(View)];std::memcpy(untouched,&view,sizeof(View));
    cugeo_geometry_cuda_device_lease* lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);const auto released=leases.released(),live=leases.live();
    borrow_failure=CUGEO_GEOMETRY_CUDA_CAPACITY;const auto status=borrow(handle,consumer,&view,&lease,nullptr);borrow_failure=CUGEO_GEOMETRY_CUDA_SUCCESS;
    const bool unpublished=status==CUGEO_GEOMETRY_CUDA_CAPACITY&&!lease&&!std::memcmp(untouched,&view,sizeof(View));
    const bool retired=leases.released()==released+1&&leases.live()==live&&!leases.refused()&&memory(context).host_reserved_bytes==16*live;
    if (!unpublished||!retired) std::cerr<<entry<<": failed borrow returned "<<status<<" and left "<<leases.live()-live<<" private lease(s) live\n";
    struct { View view; uint64_t extension; } extended{};extended.view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(View);extended.view.struct_size=sizeof(extended);
    const auto held=leases.live();
    expect(borrow(handle,consumer,&extended.view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&lease&&leases.live()==held+1);
    const bool shown=extended.view.struct_size==sizeof(extended)&&!extended.extension&&published(extended.view,reinterpret_cast<CUcontext>(created[0]));
    if (!shown) std::cerr<<entry<<": successful borrow published a wrong view\n";
    expect(cugeo_geometry_cuda_device_lease_release(lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&leases.live()==held&&!leases.refused());
    return unpublished&&retired&&shown;
}
// A view the SDK rejects after a successful entry fails the borrow with
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, publishes nothing and releases its lease exactly once.
template<class View> void view_rejection_retires_lease(cugeo_geometry_cuda_context* context,cugeo_geometry_cuda_result* result,
        cugeo_geometry_cuda_status (*borrow)(cugeo_geometry_cuda_result*,CUstream,View*,cugeo_geometry_cuda_device_lease**,cugeo_geometry_cuda_diagnostic*)) {
    View view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(View);unsigned char untouched[sizeof(View)];std::memcpy(untouched,&view,sizeof(View));
    cugeo_geometry_cuda_device_lease* lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);const auto released=leases.released();
    reserved_view=true;const auto status=borrow(result,reinterpret_cast<CUstream>(0x10),&view,&lease,nullptr);reserved_view=false;
    expect(status==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!lease&&!std::memcmp(untouched,&view,sizeof(View)));
    expect(leases.released()==released+1&&!leases.live()&&!leases.refused()&&!memory(context).host_reserved_bytes);
}
void failed_borrows_retire_published_leases(const cugeo_geometry_cuda_context_options& options) {
    selected=0;cugeo_geometry_cuda_context* context=nullptr;expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_geometry_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);input.kind=CUGEO_GEOMETRY_CUDA_POINT;input.rows=7;
    cugeo_geometry_cuda_geometry *points=nullptr,*regions=nullptr;expect(cugeo_geometry_cuda_geometry_upload(context,&input,&points,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    input.kind=CUGEO_GEOMETRY_CUDA_REGION;expect(cugeo_geometry_cuda_geometry_upload(context,&input,&regions,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    const auto result_of=[&](uint32_t kind) {
        cugeo_geometry_cuda_pairs_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairs_request);request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
        cugeo_geometry_cuda_result* result=nullptr;pairs_kind=kind;
        expect(cugeo_geometry_cuda_evaluate_pairs(context,points,regions,&request,&result,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&result);
        pairs_kind=CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS;return result;
    };
    unsigned broken=!borrow_retires_failed_lease("cugeo_geometry_cuda_geometry_borrow_row_states_device",context,points,cugeo_geometry_cuda_geometry_borrow_row_states_device);
    broken+=!borrow_retires_failed_lease("cugeo_geometry_cuda_geometry_borrow_storage_device",context,points,cugeo_geometry_cuda_geometry_borrow_storage_device);
    struct ResultSite { const char* entry; uint32_t kind; bool (*check)(const char*,cugeo_geometry_cuda_context*,cugeo_geometry_cuda_result*); };
    const ResultSite sites[]={
        {"cugeo_geometry_cuda_result_borrow_device",CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_device); }},
        {"cugeo_geometry_cuda_result_borrow_rows_device",CUGEO_GEOMETRY_CUDA_RESULT_PAIRS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_rows_device); }},
        {"cugeo_geometry_cuda_result_borrow_point_metrics_device",CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_point_metrics_device); }},
        {"cugeo_geometry_cuda_result_borrow_point_pair_metrics_device",CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_point_pair_metrics_device); }},
        {"cugeo_geometry_cuda_result_borrow_point_coordinates_device",CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_point_coordinates_device); }},
        {"cugeo_geometry_cuda_result_borrow_grouped_point_hull_areas_device",CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_grouped_point_hull_areas_device); }},
        {"cugeo_geometry_cuda_result_borrow_region_pair_areas_device",CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_region_pair_areas_device); }},
        {"cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device",CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device); }},
        {"cugeo_geometry_cuda_result_borrow_point_region_knn_bound_device",CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_point_region_knn_bound_device); }},
        {"cugeo_geometry_cuda_result_borrow_point_region_reductions_device",CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_point_region_reductions_device); }},
        {"cugeo_geometry_cuda_result_borrow_point_region_classifications_device",CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS,[](const char* e,cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_result* r) { return borrow_retires_failed_lease(e,c,r,cugeo_geometry_cuda_result_borrow_point_region_classifications_device); }},
    };
    for (const auto& site:sites) { cugeo_geometry_cuda_result* result=result_of(site.kind);broken+=!site.check(site.entry,context,result);cugeo_geometry_cuda_result_release(result); }
    cugeo_geometry_cuda_result* areas=result_of(CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS);
    cugeo_geometry_cuda_result* classes=result_of(CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS);
    view_rejection_retires_lease(context,areas,cugeo_geometry_cuda_result_borrow_region_pair_areas_device);
    view_rejection_retires_lease(context,classes,cugeo_geometry_cuda_result_borrow_point_region_classifications_device);
    cugeo_geometry_cuda_result_release(areas);cugeo_geometry_cuda_result_release(classes);
    cugeo_geometry_cuda_geometry_release(points);cugeo_geometry_cuda_geometry_release(regions);cugeo_geometry_cuda_context_release(context);
    expect(!broken&&!leases.live()&&!leases.refused());
}
// A pair cursor whose cancellation token cannot be allocated fails with
// CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED, host memory exhaustion (api.h), in the return
// value and the diagnostic; it publishes no cursor, never reaches the
// provider's cursor_create, and returns the host bytes it reserved.
void pair_cursor_cancellation_exhaustion(const cugeo_geometry_cuda_context_options& options) {
    selected=0;pair_cursor_callbacks=true;cugeo_geometry_cuda_context* context=nullptr;expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);pair_cursor_callbacks=false;
    cugeo_geometry_cuda_geometry_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);input.kind=CUGEO_GEOMETRY_CUDA_POINT;input.rows=7;
    cugeo_geometry_cuda_geometry *points=nullptr,*regions=nullptr;expect(cugeo_geometry_cuda_geometry_upload(context,&input,&points,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    input.kind=CUGEO_GEOMETRY_CUDA_REGION;expect(cugeo_geometry_cuda_geometry_upload(context,&input,&regions,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_group_keys keys=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_group_keys);keys.form=CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;keys.rows=7;cugeo_geometry_cuda_index* index=nullptr;
    expect(cugeo_geometry_cuda_index_prepare(context,regions,&keys,&index,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_prepared_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_prepared_request);
    request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;request.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;request.consumer=CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    cugeo_geometry_cuda_pair_cursor* cursor=reinterpret_cast<cugeo_geometry_cuda_pair_cursor*>(1);cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    expect(cugeo_geometry_cuda_pair_cursor_create(context,points,index,&request,&cursor,nullptr,&diagnostic)==CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED);
    expect(!cursor&&diagnostic.status==CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED&&!pair_cursor_creates);
    expect(pair_cursor_reservations!=0&&!pair_cursor_host_reserved);
    cugeo_geometry_cuda_index_release(index);cugeo_geometry_cuda_geometry_release(points);cugeo_geometry_cuda_geometry_release(regions);cugeo_geometry_cuda_context_release(context);
}
// A borrow whose cleanup release fails keeps that private lease owned
// (provider.h): the borrow still returns its own status and publishes
// nothing, the lease stays live, and the last release of the borrowed handle
// releases it before the handle and its context are destroyed. In the
// row-state case host allocations fail around the entry: a successful borrow
// of a fresh handle and a kept lease allocate nothing, the first kept lease
// takes the handle's inline slot, and a later borrow that cannot get room for
// a second one fails with CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED before its entry; the
// next failed retirement then keeps a second lease. With
// `fails_again` the release at teardown fails too, and the handle and the
// context stay allocated with the lease. The borrow is a failing row-state
// acquire, or with `rejected` a region-pair-area view the SDK rejects.
void failed_retirement_keeps_lease(const cugeo_geometry_cuda_context_options& options,bool rejected,bool fails_again) {
    selected=0;cugeo_geometry_cuda_context* context=nullptr;expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&context,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_geometry_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);input.kind=CUGEO_GEOMETRY_CUDA_POINT;input.rows=7;
    cugeo_geometry_cuda_geometry *points=nullptr,*regions=nullptr;expect(cugeo_geometry_cuda_geometry_upload(context,&input,&points,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    input.kind=CUGEO_GEOMETRY_CUDA_REGION;expect(cugeo_geometry_cuda_geometry_upload(context,&input,&regions,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_result* areas=nullptr;cugeo_geometry_cuda_pairs_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairs_request);request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    pairs_kind=CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS;expect(cugeo_geometry_cuda_evaluate_pairs(context,points,regions,&request,&areas,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    pairs_kind=CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS;
    const auto consumer=reinterpret_cast<CUstream>(0x10);
    cugeo_geometry_cuda_device_lease* lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    if (rejected) {
        cugeo_geometry_cuda_cuda_region_pair_area_result_view view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_region_pair_area_result_view);view.length=999;
        leases.fail_next_release();reserved_view=true;
        expect(cugeo_geometry_cuda_result_borrow_region_pair_areas_device(areas,consumer,&view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!lease&&view.length==999);
        reserved_view=false;
    } else {
        cugeo_geometry_cuda_cuda_geometry_row_state_view view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
        fail_allocations_until_entry=true;
        auto status=cugeo_geometry_cuda_geometry_borrow_row_states_device(points,consumer,&view,&lease,nullptr);
        allocations_fail=fail_allocations_until_entry=false;
        expect(status==CUGEO_GEOMETRY_CUDA_SUCCESS&&lease&&cugeo_geometry_cuda_device_lease_release(lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
        for (unsigned kept=1;kept<=2;++kept) {
            view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);view.length=999;
            leases.fail_next_release();borrow_failure=CUGEO_GEOMETRY_CUDA_CAPACITY;fail_allocations_after_entry=true;
            cugeo_geometry_cuda_diagnostic diagnostic=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            status=cugeo_geometry_cuda_geometry_borrow_row_states_device(points,consumer,&view,&lease,&diagnostic);
            allocations_fail=fail_allocations_after_entry=false;borrow_failure=CUGEO_GEOMETRY_CUDA_SUCCESS;
            expect(status==CUGEO_GEOMETRY_CUDA_CAPACITY&&!lease&&view.length==999&&diagnostic.status==CUGEO_GEOMETRY_CUDA_CAPACITY&&leases.live()==kept);
            if (kept==2) break;
            const auto acquires=row_acquires;fail_allocations_until_entry=true;
            status=cugeo_geometry_cuda_geometry_borrow_row_states_device(points,consumer,&view,&lease,nullptr);
            allocations_fail=fail_allocations_until_entry=false;
            expect(status==CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED&&!lease&&row_acquires==acquires&&leases.live()==kept);
        }
    }
    const auto kept=leases.live(),settled=leases.released();
    expect(kept==(rejected ? 1u : 2u)&&!leases.refused()&&memory(context).host_reserved_bytes==16*kept);
    cugeo_geometry_cuda_geometry* borrowed_geometry=rejected ? nullptr : points;
    cugeo_geometry_cuda_result* borrowed_result=rejected ? areas : nullptr;
    cugeo_geometry_cuda_context_release(context);
    if (rejected) { cugeo_geometry_cuda_geometry_release(points);cugeo_geometry_cuda_geometry_release(regions); }
    else { cugeo_geometry_cuda_result_release(areas);cugeo_geometry_cuda_geometry_release(regions); }
    const auto resources=destroyed[0],contexts=contexts_destroyed[0];
    expect(leases.live()==kept&&leases.released()==settled);
    if (fails_again) leases.fail_next_release();
    if (rejected) cugeo_geometry_cuda_result_release(borrowed_result); else cugeo_geometry_cuda_geometry_release(borrowed_geometry);
    if (fails_again) {
        expect(leases.live()==kept&&leases.released()==settled&&destroyed[0]==resources&&contexts_destroyed[0]==contexts);
    } else {
        expect(!leases.live()&&leases.released()==settled+kept&&!leases.refused());
        expect(destroyed_at_release==resources&&contexts_destroyed_at_release==contexts);
        expect(destroyed[0]==resources+1&&contexts_destroyed[0]==contexts+1);
    }
}
int main() {
    cugeo_geometry_cuda_context_options options=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    options.profile=CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes=options.host_output_bytes=options.output_rows=options.point_tile=options.work_per_launch=1;
    cugeo_geometry_cuda_context *ca=nullptr,*cb=nullptr; expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&ca,nullptr)==0);
    selected=1; expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&cb,nullptr)==0);
    cugeo_geometry_cuda_geometry_desc input=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc); input.kind=CUGEO_GEOMETRY_CUDA_POINT; input.rows=7;
    cugeo_geometry_cuda_geometry *pa=nullptr,*pb=nullptr,*za=nullptr,*zb=nullptr;
    expect(cugeo_geometry_cuda_geometry_upload(ca,&input,&pa,nullptr)==0); expect(cugeo_geometry_cuda_geometry_upload(cb,&input,&pb,nullptr)==0);
    cugeo_geometry_cuda_cuda_grouped_point_rows_desc grouped_points=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_grouped_point_rows_desc);
    cugeo_geometry_cuda_result* grouped_areas=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(ca,pa,&grouped_points,&grouped_areas,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!grouped_areas);
    cugeo_geometry_cuda_result* grouped_vertices=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_select_grouped_point_hull_vertices_device(ca,pa,&grouped_points,&grouped_vertices,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!grouped_vertices);
    cugeo_geometry_cuda_geometry_info metadata=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    expect(cugeo_geometry_cuda_geometry_get_info(ca,pa,&metadata,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    expect(info_dispatches==1);
    expect(metadata.provider==CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP && metadata.profile==CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS);
    expect(metadata.kind==CUGEO_GEOMETRY_CUDA_POINT && metadata.family_mask==CUGEO_GEOMETRY_CUDA_FAMILY_POINT && metadata.axes_mask==CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
    expect(metadata.rows==7 && metadata.vertices==7 && metadata.identity.hi==11 && metadata.owned_device_bytes==4096);
    for (info_variant=1;info_variant<=13;++info_variant) {
        metadata=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); metadata.rows=999;
        expect(cugeo_geometry_cuda_geometry_get_info(ca,pa,&metadata,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && metadata.rows==999);
    }
    info_variant=0;
    const auto malformed_dispatches=info_dispatches;
    metadata.rows=999;
    expect(cugeo_geometry_cuda_geometry_get_info(cb,pa,&metadata,nullptr)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && info_dispatches==malformed_dispatches && metadata.rows==999);
    metadata.struct_size=8; expect(cugeo_geometry_cuda_geometry_get_info(ca,pa,&metadata,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && info_dispatches==malformed_dispatches);
    metadata=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); metadata.struct_size=sizeof(metadata)-1;
    expect(cugeo_geometry_cuda_geometry_get_info(ca,pa,&metadata,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && info_dispatches==malformed_dispatches);
    metadata=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); metadata.reserved[0]=1;
    expect(cugeo_geometry_cuda_geometry_get_info(ca,pa,&metadata,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && info_dispatches==malformed_dispatches);
    metadata=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    expect(cugeo_geometry_cuda_geometry_get_info(ca,pa,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && info_dispatches==malformed_dispatches);
    struct ExtendedInfo { cugeo_geometry_cuda_geometry_info value; uint64_t extension; } extended{};
    extended.value=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); extended.value.struct_size=sizeof(extended);
    expect(cugeo_geometry_cuda_geometry_get_info(ca,pa,&extended.value,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS && info_dispatches==malformed_dispatches+1);
    expect(extended.value.struct_size==sizeof(extended) && extended.value.rows==7 && !extended.extension);
    extended.value=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info); extended.value.struct_size=sizeof(extended); extended.extension=1;
    expect(cugeo_geometry_cuda_geometry_get_info(ca,pa,&extended.value,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && info_dispatches==malformed_dispatches+1);
    const auto consumer=reinterpret_cast<CUstream>(0x10);
    cugeo_geometry_cuda_cuda_geometry_row_state_view row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
    cugeo_geometry_cuda_device_lease* lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS && lease);
    expect(row_view.kind==CUGEO_GEOMETRY_CUDA_POINT && row_view.provider==CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP && row_view.encoding==CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8);
    expect(row_view.length==7 && row_view.bytes==7 && row_view.states==row_states && row_view.cuda_context==reinterpret_cast<CUcontext>(created[0]) && row_view.device_ordinal==3);
    expect(memory(ca).host_reserved_bytes==16&&memory(ca).owned_device_bytes==4096);
    leases.fail_next_release(); expect(cugeo_geometry_cuda_device_lease_release(lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR);
    expect(memory(ca).host_reserved_bytes==16&&memory(ca).owned_device_bytes==4096);
    expect(cugeo_geometry_cuda_device_lease_release(lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS && leases.released()==1 && !memory(ca).host_reserved_bytes);
    row_variant=3;leases.fail_next_release();row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);row_view.length=999;lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    const auto before_malformed_release=leases.released();
    expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !lease && row_view.length==999);
    expect(!memory(ca).host_reserved_bytes&&leases.released()==before_malformed_release);
    row_variant=0;row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
    expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&lease&&memory(ca).host_reserved_bytes==16);
    expect(cugeo_geometry_cuda_device_lease_release(lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&memory(ca).host_reserved_bytes==16);
    expect(cugeo_geometry_cuda_device_lease_release(lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&!memory(ca).host_reserved_bytes);
    const auto cleanups=leases.released();
    for (row_variant=1;row_variant<=13;++row_variant) {
        row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view); row_view.length=999; lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
        expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !lease && row_view.length==999);
    }
    row_variant=0; expect(leases.released()==cleanups&&!leases.refused());
    row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view); lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    const auto before_default=row_dispatches;
    expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,nullptr,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !lease && row_dispatches==before_default);
    expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,reinterpret_cast<CUstream>(0x20),&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !lease);
    row_view.reserved1=1; expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !lease);
    for (unsigned i=0;i<4;++i) {
        row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);row_view.reserved[i]=1;const auto before=row_dispatches;
        expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !lease && row_dispatches==before);
    }
    row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view); row_view.struct_size=8;
    expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !lease);
    row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view); row_view.struct_size=sizeof(row_view)-1;
    expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(pa,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !lease);
    selected=0;callback_available=false;cugeo_geometry_cuda_context* unavailable_context=nullptr;expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&unavailable_context,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);callback_available=true;
    cugeo_geometry_cuda_geometry* unavailable_geometry=nullptr;expect(cugeo_geometry_cuda_geometry_upload(unavailable_context,&input,&unavailable_geometry,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(unavailable_geometry,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!lease);
    cugeo_geometry_cuda_geometry_release(unavailable_geometry);cugeo_geometry_cuda_context_release(unavailable_context);
    cugeo_geometry_cuda_geometry_desc empty=input; empty.rows=0; cugeo_geometry_cuda_geometry* zero=nullptr; expect(cugeo_geometry_cuda_geometry_upload(ca,&empty,&zero,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view); expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(zero,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    expect(!row_view.length && !row_view.bytes && !row_view.states); cugeo_geometry_cuda_geometry_release(zero); cugeo_geometry_cuda_device_lease_release(lease,nullptr);
    selected=0;cugeo_geometry_cuda_context* early_context=nullptr;expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&early_context,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_geometry* early_geometry=nullptr;expect(cugeo_geometry_cuda_geometry_upload(early_context,&input,&early_geometry,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    row_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);expect(cugeo_geometry_cuda_geometry_borrow_row_states_device(early_geometry,consumer,&row_view,&lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS);
    cugeo_geometry_cuda_geometry_release(early_geometry);cugeo_geometry_cuda_context_release(early_context);expect(contexts_destroyed[0]==1);
    expect(cugeo_geometry_cuda_device_lease_release(lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS && contexts_destroyed[0]==2);
    input.kind=CUGEO_GEOMETRY_CUDA_REGION; expect(cugeo_geometry_cuda_geometry_upload(ca,&input,&za,nullptr)==0); expect(cugeo_geometry_cuda_geometry_upload(cb,&input,&zb,nullptr)==0);
    cugeo_geometry_cuda_cuda_region_pair_selection_desc selected_pairs=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_region_pair_selection_desc);
    cugeo_geometry_cuda_result* selected_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_evaluate_selected_region_pairs_device(ca,za,za,CUGEO_GEOMETRY_CUDA_CONTAINS,&selected_pairs,
        &selected_result,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION && !selected_result);
    {
        // The optional device region-selection callback is absent from this
        // host double: ownership and kind are checked first, then the table.
        cugeo_geometry_cuda_cuda_row_selection_desc rows=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_row_selection_desc);
        cugeo_geometry_cuda_result* mask=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        expect(cugeo_geometry_cuda_region_selection_create_device(ca,zb,&rows,&mask,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER&&!mask);
        expect(cugeo_geometry_cuda_region_selection_create_device(ca,pa,&rows,&mask,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!mask);
        expect(cugeo_geometry_cuda_region_selection_create_device(ca,za,&rows,&mask,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!mask);
    }
    cugeo_geometry_cuda_literal_region_intersects_request region_request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_literal_region_intersects_request);
    region_request.row_count=7;
    cugeo_geometry_cuda_result* region_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_filter_literal_region_intersects(ca,za,zb,&region_request,&region_result,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !region_result && region_filters==0);
    expect(cugeo_geometry_cuda_filter_literal_region_intersects(ca,pa,za,&region_request,&region_result,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !region_result && region_filters==0);
    region_request.reserved0=1;
    expect(cugeo_geometry_cuda_filter_literal_region_intersects(ca,za,za,&region_request,&region_result,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !region_result && region_filters==0);
    region_request.reserved0=0;
    expect(cugeo_geometry_cuda_filter_literal_region_intersects(ca,za,za,&region_request,&region_result,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS && region_result && region_filters==1);
    int64_t selected_keys[7]={};uint8_t selected_validity[7]={1,1,1,1,1,1,1};
    cugeo_geometry_cuda_group_keys selected_grouping=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_group_keys);selected_grouping.rows=7;selected_grouping.values=selected_keys;selected_grouping.validity=selected_validity;
    cugeo_geometry_cuda_index* selected_index_handle=reinterpret_cast<cugeo_geometry_cuda_index*>(1);
    cugeo_geometry_cuda_selected_index_telemetry selected_telemetry=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_selected_index_telemetry);
    cugeo_geometry_cuda_stats selected_stats=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    expect(cugeo_geometry_cuda_index_prepare_selected(ca,za,nullptr,&selected_grouping,&selected_index_handle,&selected_telemetry,&selected_stats,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!selected_index_handle&&selected_preparations==0);
    expect(cugeo_geometry_cuda_index_prepare_selected(cb,zb,region_result,&selected_grouping,&selected_index_handle,&selected_telemetry,&selected_stats,nullptr)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER&&!selected_index_handle&&selected_preparations==0);
    expect(cugeo_geometry_cuda_index_prepare_selected(ca,zb,region_result,&selected_grouping,&selected_index_handle,&selected_telemetry,&selected_stats,nullptr)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER&&!selected_index_handle&&selected_preparations==0);
    selected_telemetry.struct_size=8;
    expect(cugeo_geometry_cuda_index_prepare_selected(ca,za,region_result,&selected_grouping,&selected_index_handle,&selected_telemetry,&selected_stats,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!selected_index_handle&&selected_preparations==0);
    selected_telemetry=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_selected_index_telemetry);
    expect(cugeo_geometry_cuda_index_prepare_selected(ca,za,region_result,&selected_grouping,&selected_index_handle,&selected_telemetry,&selected_stats,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&selected_index_handle&&selected_preparations==1);
    expect(selected_telemetry.input_rows==7&&selected_telemetry.selected_rows==7&&selected_telemetry.index_preparation_count==1&&selected_stats.output_count==7);
    // Group keys are checked before either prepare entry allocates its index
    // handle: an invalid descriptor is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR even when every
    // host allocation fails, and the provider never sees it. A valid
    // descriptor under the same failure shows the failure is armed.
    {
        cugeo_geometry_cuda_group_keys invalid=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_group_keys);
        invalid.form=CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;invalid.rows=7;invalid.reserved0=1;
        cugeo_geometry_cuda_group_keys valid=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_group_keys);
        valid.form=CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;valid.rows=7;
        const auto whole_before=index_preparations,selected_before=selected_preparations;
        cugeo_geometry_cuda_index* refused=reinterpret_cast<cugeo_geometry_cuda_index*>(1);
        allocations_fail=true;
        const auto whole_invalid=cugeo_geometry_cuda_index_prepare(ca,za,&invalid,&refused,nullptr,nullptr);
        const auto whole_refused=refused;
        const auto selected_invalid=cugeo_geometry_cuda_index_prepare_selected(ca,za,region_result,&invalid,&refused,nullptr,nullptr,nullptr);
        const auto selected_refused=refused;
        const auto whole_valid=cugeo_geometry_cuda_index_prepare(ca,za,&valid,&refused,nullptr,nullptr);
        const auto selected_valid=cugeo_geometry_cuda_index_prepare_selected(ca,za,region_result,&valid,&refused,nullptr,nullptr,nullptr);
        allocations_fail=false;
        expect(whole_invalid==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!whole_refused);
        expect(selected_invalid==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!selected_refused);
        expect(whole_valid==CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED&&selected_valid==CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED&&!refused);
        expect(index_preparations==whole_before&&selected_preparations==selected_before);
    }
    cugeo_geometry_cuda_point_region_nearest_request nearest_request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_nearest_request);
    nearest_request.distance_mode=CUGEO_GEOMETRY_CUDA_KNN_PLANAR;nearest_request.query_count=7;nearest_request.k=1;
    cugeo_geometry_cuda_point_region_nearest_cursor* nearest_cursor=reinterpret_cast<cugeo_geometry_cuda_point_region_nearest_cursor*>(1);
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(ca,pa,selected_index_handle,&nearest_request,&nearest_cursor,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!nearest_cursor);
    cugeo_geometry_cuda_cuda_row_selection_desc nearest_selection=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_row_selection_desc);
    nearest_selection.count=7;nearest_selection.rows=reinterpret_cast<const uint64_t*>(8);nearest_selection.rows_bytes=56;
    nearest_cursor=reinterpret_cast<cugeo_geometry_cuda_point_region_nearest_cursor*>(1);
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(ca,pa,selected_index_handle,&nearest_request,&nearest_selection,&nearest_cursor,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!nearest_cursor);
    cugeo_geometry_cuda_point_region_knn_bound_request upper_request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_knn_bound_request);
    upper_request.distance_mode=CUGEO_GEOMETRY_CUDA_KNN_PLANAR;upper_request.aggregate=CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG;upper_request.direction=CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER;upper_request.query_count=7;upper_request.k=1;
    cugeo_geometry_cuda_point_region_knn_bound_cursor* upper_cursor=reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(1);
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(ca,pa,selected_index_handle,&upper_request,&upper_cursor,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!upper_cursor);
    upper_cursor=reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(1);
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(ca,pa,selected_index_handle,&upper_request,&nearest_selection,&upper_cursor,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION&&!upper_cursor);
    upper_cursor=reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(1);
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(ca,pa,selected_index_handle,&upper_request,nullptr,&upper_cursor,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!upper_cursor);
    cugeo_geometry_cuda_cuda_point_region_accumulator_desc reduction_accumulator=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_accumulator_desc);
    reduction_accumulator.kind=CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID;reduction_accumulator.validity_encoding=CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    cugeo_geometry_cuda_cuda_point_region_reduction_desc reduction_request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_reduction_desc);
    reduction_request.spatial=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_prepared_request);reduction_request.spatial.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    reduction_request.spatial.operand_order=CUGEO_GEOMETRY_CUDA_POINT_REGION;reduction_request.spatial.consumer=CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
    reduction_request.accumulators=&reduction_accumulator;reduction_request.accumulator_count=1;reduction_request.accumulators_bytes=sizeof(reduction_accumulator);
    reduction_request.cuda_context=reinterpret_cast<CUcontext>(created[0]);reduction_request.producer_stream=consumer;reduction_request.device_ordinal=3;
    cugeo_geometry_cuda_point_region_reduction_telemetry reduction_telemetry=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_point_region_reduction_telemetry);
    cugeo_geometry_cuda_result* reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    for (const auto size:{sizeof(reduction_request.spatial)-1,sizeof(reduction_request.spatial)+8}) {
        reduction_request.spatial.struct_size=size;
        reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!reduction_result&&!reduction_dispatches);
    }
    reduction_request.spatial.struct_size=sizeof(reduction_request.spatial);
    reduction_request.spatial.operation=CUGEO_GEOMETRY_CUDA_DWITHIN;
    reduction_request.spatial.radius=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_radius_desc);
    reduction_request.spatial.radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    reduction_request.spatial.radius.scalar_validity=1;
    reduction_request.spatial.radius.scalar_value=1;
    reduction_request.spatial.radius.count=1;
    for (const auto size:{sizeof(cugeo_geometry_cuda_radius_desc)-1,sizeof(cugeo_geometry_cuda_radius_desc)+8}) {
        reduction_request.spatial.radius.struct_size=size;
        reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!reduction_result&&!reduction_dispatches);
    }
    reduction_request.spatial.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    reduction_request.spatial.radius={};
    reduction_request.accumulators_bytes=sizeof(reduction_accumulator)-1;
    reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!reduction_result&&!reduction_dispatches);
    reduction_request.accumulators_bytes=sizeof(reduction_accumulator);
    alignas(cugeo_geometry_cuda_cuda_point_region_accumulator_desc) unsigned char misaligned[sizeof(reduction_accumulator)+1];
    std::memcpy(misaligned+1,&reduction_accumulator,sizeof(reduction_accumulator));
    reduction_request.accumulators=reinterpret_cast<const cugeo_geometry_cuda_cuda_point_region_accumulator_desc*>(misaligned+1);
    reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!reduction_result&&!reduction_dispatches);
    reduction_request.accumulators=&reduction_accumulator;
    reduction_request.accumulator_count=UINT64_MAX;
    reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_UNSUPPORTED&&!reduction_result&&!reduction_dispatches);
    reduction_request.accumulator_count=1;
    reduction_request.reserved[0]=1;
    expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!reduction_result&&!reduction_dispatches);
    reduction_request.reserved[0]=0;reduction_accumulator.reserved[0]=1;reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!reduction_result&&!reduction_dispatches);
    reduction_accumulator.reserved[0]=0;struct ExtendedAccumulator { cugeo_geometry_cuda_cuda_point_region_accumulator_desc value; uint64_t extension; } extended_accumulator{};
    extended_accumulator.value=reduction_accumulator;extended_accumulator.value.struct_size=sizeof(extended_accumulator);reduction_request.accumulators=&extended_accumulator.value;reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!reduction_result&&!reduction_dispatches);
    reduction_request.accumulators=nullptr;reduction_result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR&&!reduction_result&&!reduction_dispatches);
    reduction_request.accumulators=&reduction_accumulator;
    expect(cugeo_geometry_cuda_reduce_prepared_point_regions_device(ca,pa,selected_index_handle,&reduction_request,&reduction_result,&reduction_telemetry,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&reduction_result&&reduction_dispatches==1);
    cugeo_geometry_cuda_cuda_point_region_reduction_result_view reduction_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_reduction_result_view);
    cugeo_geometry_cuda_device_lease* reduction_lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);const auto reduction_releases=leases.released();
    reduction_borrow_variant=1;
    expect(cugeo_geometry_cuda_result_borrow_point_region_reductions_device(reduction_result,consumer,&reduction_view,&reduction_lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!reduction_lease&&leases.released()==reduction_releases+1&&!memory(ca).host_reserved_bytes);
    reduction_borrow_variant=2;reduction_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_reduction_result_view);reduction_lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    expect(cugeo_geometry_cuda_result_borrow_point_region_reductions_device(reduction_result,consumer,&reduction_view,&reduction_lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!reduction_lease&&leases.released()==reduction_releases+2&&!memory(ca).host_reserved_bytes);
    reduction_borrow_variant=3;reduction_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_reduction_result_view);reduction_lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    expect(cugeo_geometry_cuda_result_borrow_point_region_reductions_device(reduction_result,consumer,&reduction_view,&reduction_lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!reduction_lease&&leases.released()==reduction_releases+3&&!memory(ca).host_reserved_bytes);
    reduction_borrow_variant=4;reduction_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_reduction_result_view);reduction_lease=reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    expect(cugeo_geometry_cuda_result_borrow_point_region_reductions_device(reduction_result,consumer,&reduction_view,&reduction_lease,nullptr)==CUGEO_GEOMETRY_CUDA_DEVICE_ERROR&&!reduction_lease&&leases.released()==reduction_releases+4&&!memory(ca).host_reserved_bytes);
    reduction_borrow_variant=0;reduction_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_point_region_reduction_result_view);
    expect(cugeo_geometry_cuda_result_borrow_point_region_reductions_device(reduction_result,consumer,&reduction_view,&reduction_lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&reduction_lease&&memory(ca).host_reserved_bytes==16);
    cugeo_geometry_cuda_result_release(reduction_result);expect(cugeo_geometry_cuda_device_lease_release(reduction_lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&!memory(ca).host_reserved_bytes&&!leases.refused());
    cugeo_geometry_cuda_index_release(selected_index_handle);
    cugeo_geometry_cuda_result_release(region_result);
    cugeo_geometry_cuda_pairs_request request=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairs_request); request.operation=CUGEO_GEOMETRY_CUDA_INTERSECTS;
    cugeo_geometry_cuda_result* result=reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_evaluate_pairs(ca,pa,zb,&request,&result,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !result && dispatches==0);
    expect(cugeo_geometry_cuda_evaluate_pairs(cb,pb,za,&request,&result,nullptr,nullptr)==CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !result && dispatches==0);
    expect(cugeo_geometry_cuda_evaluate_pairs(ca,pa,za,&request,&result,nullptr,nullptr)==0 && result && dispatches==1);
    cugeo_geometry_cuda_cuda_result_view result_view=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);cugeo_geometry_cuda_device_lease* result_lease=nullptr;
    expect(cugeo_geometry_cuda_result_borrow_device(result,consumer,&result_view,&result_lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&result_lease&&memory(ca).host_reserved_bytes==16);
    cugeo_geometry_cuda_context_release(ca); cugeo_geometry_cuda_context_release(cb); expect(contexts_destroyed[0]==2 && contexts_destroyed[1]==0);
    cugeo_geometry_cuda_geometry_release(pa); cugeo_geometry_cuda_geometry_release(za); cugeo_geometry_cuda_geometry_release(pb); cugeo_geometry_cuda_geometry_release(zb);
    cugeo_geometry_cuda_result_release(result);expect(destroyed[0]==8 && destroyed[1]==2 && contexts_destroyed[0]==2 && contexts_destroyed[1]==1);
    expect(cugeo_geometry_cuda_device_lease_release(result_lease,nullptr)==CUGEO_GEOMETRY_CUDA_SUCCESS&&destroyed[0]==9&&contexts_destroyed[0]==3);
    expect(!leases.refused()&&!leases.live());
    nearest_and_knn_bound_leases(options);
    pair_cursor_cancellation_exhaustion(options);
    failed_borrows_retire_published_leases(options);
    failed_retirement_keeps_lease(options,false,false);
    failed_retirement_keeps_lease(options,true,false);
    failed_retirement_keeps_lease(options,true,true);
    std::cout<<"host provider doubles: cross-provider rejection before dispatch and owning destruction after parent release pass\n";
}
