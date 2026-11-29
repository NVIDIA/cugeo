// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fragment_internal.hpp"
#include "point_region_continuation.hpp"
#include "point_region_order.hpp"
#include "../fragments/proximity_query.h"
#include <cfloat>
namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
struct Cursor {
    Context* owner;
    Geometry* points;
    cugeo_geometry_cuda_rt_points point_view{};
    Operands operands;
    Index* index;
    cugeo_geometry_cuda_prepared_request request;
    Prepared prepared;
    cugeo_geometry_cuda_query_domain source_domain{};
    uint64_t window_end=0,order_pages=0,order_declines=0;
    bool window_done=false;
    void* cancel;
    std::unique_ptr<Buffer> storage,lane_storage;
    PointOrder point_order;
    cugeo_geometry_cuda_query_control* control=nullptr;
    uint64_t* next_point=nullptr;
    uint8_t* lanes=nullptr;
    const uint8_t* proximity_flags=nullptr;
    proximity_morton::View proximity_morton{};
    uint32_t proximity_morton_decline=CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;
    // DWithin walks warp-cooperative Point groups (proximity_query.h).
    bool proximity_groups=false;
    // tile is the persistent lane count. yield/quiet_batch drive the adaptive
    // host progress-check interval and persist across pages.
    uint64_t tile=0,host_bytes=0,yield=0,quiet_batch=1;
    uint32_t state=CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status status=CUGEO_GEOMETRY_CUDA_SUCCESS;
    Cursor(Context *c, Geometry *p, Index *i, const cugeo_geometry_cuda_prepared_request &r, void *token,
           cugeo_geometry_cuda_stats *stats)
        : owner(c), points(p), index(i), request(r), prepared(c, p, i, r), cancel(token) {
        operands.context = c;
        operands.stats = stats;
        source_domain=prepared.domain;
        point_view=operands.states(points);
        c->reserve_host(sizeof(Cursor),"cursor metadata exceeds host budget");
        host_bytes=sizeof(Cursor);
    }
    ~Cursor() { owner->release_host(host_bytes); }
    void load_window(cugeo_geometry_cuda_stats* stats,bool* started=nullptr) {
        auto* source=points;
        Geometry* absent=nullptr;
        const auto first=source_domain.point_begin+window_end;
        operands.stats=stats;
        const auto count=operands.window(source,absent,source_domain.point_count-window_end,
                                         first,0,UINT64_MAX,started);
        point_view=operands.points(source);
        prepared.domain=source_domain;
        prepared.domain.point_begin=first;
        prepared.domain.point_count=count;
        window_end+=count;
    }
    void record_order() {
        order_pages=add(order_pages,point_order.pages);
        order_declines=std::max<uint64_t>(order_declines,point_order.declined ? 1 : 0);
    }
    // `order_pages` serves every window this call advances to; the caller
    // releases it after its stream completes.
    void advance_window(cugeo_geometry_cuda_stats* stats,bool& started,SortStorage& order_pages) {
        point_order=PointOrder{};
        load_window(stats,&started);
        started=true;
        const bool proximity=request.operation==CUGEO_GEOMETRY_CUDA_DWITHIN;
        if (proximity)
            point_order=build_point_order(owner,&point_view,prepared,tile,order_pages,stats);
        record_order();
        submitted(cugeo_geometry_cuda_cpp_query_clear(next_point,sizeof(uint64_t),owner->stream));
        submitted(proximity_groups ? cugeo_geometry_cuda_cpp_proximity_query_groups_idle(lanes,tile,owner->stream)
                  : proximity ? cugeo_geometry_cuda_cpp_proximity_query_lanes_idle(lanes,tile,owner->stream)
                              : cugeo_geometry_cuda_cpp_query_lanes_idle(lanes,tile,owner->stream));
        if (tile) ++stats->kernel_launches;
        window_done=false;
    }
};
void cursor_path(const Cursor* cursor,cugeo_geometry_cuda_stats* stats) {
    const auto& domain=cursor->prepared.domain;
    if (!domain.point_count || !domain.region_count) {
        stats->point_region_path.branch=CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_NONE;
        stats->point_region_path.fallback_reason=CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;
        return;
    }
    if (cursor->proximity_groups) {
        stats->point_region_path.branch=CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS;
        stats->point_region_path.fallback_reason=CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;
        return;
    }
    point_region_path(cursor->prepared.view,
        cursor->request.operation==CUGEO_GEOMETRY_CUDA_DWITHIN,
        bool(cursor->proximity_morton.keys),
        cursor->proximity_morton_decline,
        &stats->point_region_path.branch,&stats->point_region_path.fallback_reason);
}
}
cugeo_geometry_cuda_status cursor_create(void* context,void* point_resource,void* index_resource,const cugeo_geometry_cuda_prepared_request* request,void* cancel,void** out,uint32_t* state,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); Scope scope(c);
        stats->runtime_baseline=c->residency();
        AllocationPlan plan(c,stats);
        auto cursor = std::make_unique<Cursor>(c, static_cast<Geometry *>(point_resource),
                                               static_cast<Index *>(index_resource), *request, cancel, stats);
        const bool proximity=request->operation==CUGEO_GEOMETRY_CUDA_DWITHIN;
        submitted(proximity ? cugeo_geometry_cuda_cpp_proximity_query_ready() : cugeo_geometry_cuda_cpp_query_ready());
        const auto& domain=cursor->prepared.domain;
        const auto state_bytes=proximity ? cugeo_geometry_cuda_cpp_proximity_query_state_bytes() : cugeo_geometry_cuda_cpp_query_state_bytes();
        {
            Layout layout; const auto control=layout.slot(sizeof(cugeo_geometry_cuda_query_control));
            const auto next=layout.slot(sizeof(uint64_t));
            cursor->storage=std::make_unique<Buffer>(c,layout.bytes);
            cursor->control=at<cugeo_geometry_cuda_query_control>(*cursor->storage,control);
            cursor->next_point=at<uint64_t>(*cursor->storage,next);
        }
        SortStorage order_pages; Drain drain{c};
        submitted(cugeo_geometry_cuda_cpp_query_clear(cursor->next_point,sizeof(uint64_t),c->stream));
        submitted(cugeo_geometry_cuda_cpp_query_reset(cursor->control,c->stream));
        const bool evaluate=proximity ? proximity_preflight(c,&cursor->point_view,cursor->prepared,*request,cursor->control,cancel,stats) : true;
        if (!proximity) preflight(c,&cursor->point_view,cursor->prepared,*request,cursor->control,cancel,stats);
        if (cursor->points->wkb && evaluate && domain.point_count && domain.region_count)
            cursor->load_window(stats);
        const auto baseline=std::min(c->options.point_tile,domain.point_count);
        uint64_t resident=0;
        submitted(proximity ? cugeo_geometry_cuda_cpp_proximity_query_pairs_resident_lanes(&resident) : cugeo_geometry_cuda_cpp_query_pairs_resident_lanes(&cursor->prepared.view,request->operation,&resident));
        // Persistent lanes may use at most a quarter of the admitted spatial
        // capacity so pair pages retain room; the configured tile is the exact
        // fallback if the wider state cannot be admitted.
        const auto capacity_rows=point_region_state_capacity_rows(c->cap(0)/4,c->granularity,state_bytes);
        const auto point_wide=point_region_pair_lane_rows(domain.point_count,c->options.point_tile,resident,capacity_rows);
        // Lane state is admitted for the traversal this cursor runs, which
        // needs the proximity flags and the Point order.
        auto admit_lanes=[&](uint64_t wide,bool groups) {
            cursor->tile=admit_pair_lanes<Failure>(wide,baseline,CUGEO_GEOMETRY_CUDA_CAPACITY,[&](uint64_t rows) {
                cursor->lane_storage=std::make_unique<Buffer>(c,groups ? cugeo_geometry_cuda_cpp_proximity_query_group_state_bytes(rows) : mul(rows,state_bytes));
            });
            cursor->lanes=static_cast<uint8_t*>(cursor->lane_storage->address);
        };
        const bool flags_retained=bool(cursor->index->proximity_flags);
        if (proximity && evaluate && cursor->prepared.domain.region_count>1 && request->radius.scalar_value<FLT_MAX)
            build_proximity_flags(c,cursor->index,cancel,stats,cursor->storage.get());
        const bool ordered=proximity && evaluate && domain.point_count && domain.region_count;
        bool order_built=false;
        if (ordered && cursor->index->proximity_flags && domain.point_count<UINT32_MAX) {
            uint64_t group_resident=0;
            submitted(cugeo_geometry_cuda_cpp_proximity_query_groups_resident_lanes(&group_resident));
            // Group lanes that do not fit leave the cursor to per-Point lanes.
            try {
                admit_lanes(point_region_group_lane_rows(domain.point_count,c->options.point_tile,group_resident,capacity_rows),true);
            } catch (const Failure& failure) {
                if (failure.status!=CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
            }
            if (cursor->lane_storage) {
                cursor->point_order=build_point_order(c,&cursor->point_view,cursor->prepared,cursor->tile,order_pages,stats);
                order_built=true;
                // Groups need the order's spatial layout: 32 consecutive input
                // rows can span the whole domain, so their walk would visit
                // nearly every leaf (a lone Point is a group of its own).
                cursor->proximity_groups=cursor->point_order.layout() || domain.point_count==1;
                if (!cursor->proximity_groups) cursor->lane_storage.reset();
            }
        }
        if (!cursor->proximity_groups) {
            try {
                admit_lanes(point_wide,false);
            } catch (const Failure& failure) {
                // Flags this call built are optional and may hold the room
                // the mandatory per-Point lanes need; withdrawing them leaves
                // the index as this call found it, for a later cursor to build.
                if (failure.status!=CUGEO_GEOMETRY_CUDA_CAPACITY || flags_retained || !cursor->index->proximity_flags) throw;
                cursor->index->proximity_flags.reset();
                cursor->index->proximity_metadata_scanned=false;
                admit_lanes(point_wide,false);
            }
            if (proximity && evaluate)
                select_proximity_morton(c,cursor->index,request->radius.scalar_value<FLT_MAX,cancel,stats,
                                        cursor->storage.get(),cursor->lane_storage.get());
            if (ordered && !order_built)
                cursor->point_order=build_point_order(c,&cursor->point_view,cursor->prepared,cursor->tile,order_pages,stats);
        }
        submitted(cursor->proximity_groups ? cugeo_geometry_cuda_cpp_proximity_query_groups_idle(cursor->lanes,cursor->tile,c->stream)
                  : proximity ? cugeo_geometry_cuda_cpp_proximity_query_lanes_idle(cursor->lanes,cursor->tile,c->stream)
                              : cugeo_geometry_cuda_cpp_query_lanes_idle(cursor->lanes,cursor->tile,c->stream));
        if (cursor->tile) ++stats->kernel_launches;
        // Strategy state is immutable for this cursor.  A later serialized
        // cursor may publish optional index overlays, but must not change how
        // this cursor interprets already initialized continuation lanes.
        cursor->proximity_flags=cursor->index->proximity_flags
            ? static_cast<const uint8_t*>(cursor->index->proximity_flags->address)
            : nullptr;
        cursor->proximity_morton=cursor->index->proximity_morton;
        cursor->proximity_morton_decline=cursor->index->proximity_morton_decline;
        drain.retire(); checkpoint(cancel);
        if (!evaluate || !cursor->prepared.domain.point_count || !cursor->prepared.domain.region_count) cursor->state=CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
        cursor->record_order();
        stats->retained_bytes = retained_bytes(
            cursor->index, {cursor->operands.buffer(0), cursor->operands.buffer(1), cursor->storage.get(),
                            cursor->lane_storage.get(), cursor->point_order.storage.get()});
        stats->reused_index = 1;
        cursor_path(cursor.get(),stats);
        stats->context_owned_device_bytes=c->owned; record_index_reuse(cursor->index);
        *state=cursor->state; *out=cursor.release();
    });
}
void cursor_point_order(void*,void* resource,uint64_t* pages,uint64_t* declines) noexcept {
    const auto* cursor=static_cast<const Cursor*>(resource);
    *pages=cursor->order_pages; *declines=cursor->order_declines;
}
void cursor_destroy(void* context,void* resource) noexcept {
    auto* c=static_cast<Context*>(context);
    CUcontext previous=nullptr; cuCtxGetCurrent(&previous); cuCtxSetCurrent(c->context);
    int device=0,independent=0; cugeo_geometry_cuda_cpp_runtime_binding(c->options.device_ordinal,1,&device,&independent);
    delete static_cast<Cursor*>(resource);
    cugeo_geometry_cuda_cpp_runtime_binding(device,independent,nullptr,nullptr); cuCtxSetCurrent(previous);
}
cugeo_geometry_cuda_status cursor_next(void* context,void* resource,uint64_t capacity,void** out,uint32_t* state,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    auto* c=static_cast<Context*>(context); auto* cursor=static_cast<Cursor*>(resource); bool started=false;
    const auto status=guarded(d,[&] {
        Scope scope(c);
        require(cursor->state!=CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED && cursor->state!=CUGEO_GEOMETRY_CUDA_CURSOR_FAILED,cursor->status,"cursor is terminal; complete pair bag is unavailable");
        stats->runtime_baseline=c->residency();
        AllocationPlan plan(c,stats);
        SortStorage order_pages;
        auto result=make_result(c,CUGEO_GEOMETRY_CUDA_RESULT_PAIRS,cursor->state==CUGEO_GEOMETRY_CUDA_CURSOR_DONE ? 0 : capacity); Drain drain{c};
        checkpoint(cursor->cancel);
        if (cursor->window_done) cursor->advance_window(stats,started,order_pages);
        started=true;
        submitted(cugeo_geometry_cuda_cpp_query_reset(cursor->control,c->stream));
        cugeo_geometry_cuda_query_control host{};
        const auto& domain=cursor->prepared.domain;
        const bool proximity=cursor->request.operation==CUGEO_GEOMETRY_CUDA_DWITHIN;
        const auto work=proximity ? point_region_proximity_work_quantum(c->options.work_per_launch) : c->options.work_per_launch;
        // A page ends only when it is full or the domain is complete: the
        // caller's capacity, admitted above, is the page. Cancellation is
        // observed before every launch and progress is read at least once per
        // kPointRegionMaxLaunchesPerCheckpoint launches. The launches between
        // reads at most double within one next, so the idle launches issued
        // after the domain completes never exceed those that did work.
        uint64_t ramp=1;
        while (cursor->state==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && host.output_count<capacity) {
            if (cursor->window_done) cursor->advance_window(stats,started,order_pages);
            started=true;
            const auto before=host.output_count;
            const auto batch=point_region_pair_launch_batch(capacity-before,cursor->yield,cursor->quiet_batch,ramp);
            ramp=std::min(kPointRegionMaxLaunchesPerCheckpoint,2*ramp);
            for (uint64_t k=0;k<batch;++k) {
                checkpoint(cursor->cancel);
                if (cursor->proximity_groups) submitted(cugeo_geometry_cuda_cpp_proximity_query_groups_step(&cursor->point_view,&cursor->prepared.view,&domain,
                    cursor->tile,cursor->request.radius.scalar_value,cursor->proximity_flags,cursor->point_order.layout(),cursor->request.operand_order,
                    work,cursor->lanes,cursor->next_point,static_cast<uint64_t*>(result->values),reinterpret_cast<uint64_t*>(result->counts),capacity,
                    cursor->control,c->stream));
                else if (proximity) submitted(cugeo_geometry_cuda_cpp_proximity_query_pairs_lanes_step(&cursor->point_view,&cursor->prepared.view,&domain,
                    cursor->tile,cursor->request.radius.scalar_value,cursor->proximity_flags,&cursor->proximity_morton,
                    cursor->point_order.groups.order,cursor->request.operand_order,work,cursor->lanes,cursor->next_point,static_cast<uint64_t*>(result->values),
                    reinterpret_cast<uint64_t*>(result->counts),capacity,cursor->control,c->stream));
                else submitted(cugeo_geometry_cuda_cpp_query_pairs_lanes_step(&cursor->point_view,&cursor->prepared.view,&domain,
                    cursor->tile,cursor->request.operation,cursor->request.operand_order,work,cursor->lanes,cursor->next_point,
                    static_cast<uint64_t*>(result->values),reinterpret_cast<uint64_t*>(result->counts),capacity,cursor->control,c->stream));
                ++stats->kernel_launches;
            }
            host=proximity ? read_proximity(c,cursor->control,stats) : read_control(c,cursor->control,stats);
            // Warp-aggregated slot reservation may overshoot; only slots below
            // capacity were written.
            host.output_count=std::min(host.output_count,capacity);
            if (!host.pending) {
                if (cursor->points->wkb && cursor->window_end<cursor->source_domain.point_count)
                    cursor->window_done=true;
                else cursor->state=CUGEO_GEOMETRY_CUDA_CURSOR_DONE;
            }
            const auto gained=host.output_count-before;
            // A filled page only bounds the yield from below; assume it filled
            // halfway through the batch so an over-long interval halves.
            const auto observed=host.output_count>=capacity ? std::max<uint64_t>(1,batch/2) : batch;
            if (gained) { cursor->yield=std::max<uint64_t>(1,gained/observed); cursor->quiet_batch=1; }
            else { cursor->yield=0; cursor->quiet_batch=std::min(kPointRegionMaxLaunchesPerCheckpoint,2*cursor->quiet_batch); }
        }
        checkpoint(cursor->cancel);
        upload(c,result->device_count,&host.output_count,sizeof(host.output_count)); drain.retire();
        result->length=host.output_count; stats->output_count=host.output_count; stats->candidate_pairs=host.candidates;
        stats->refinement_pairs=host.refinements; stats->matched_pairs=host.matches;
        stats->edge_visits=host.edge_visits; stats->edge_skips=host.edge_skips;
        cursor_path(cursor,stats);
        stats->retained_bytes =
            retained_bytes(cursor->index, {cursor->operands.buffer(0), cursor->operands.buffer(1),
                                           cursor->storage.get(), cursor->lane_storage.get(),
                                           cursor->point_order.storage.get(), result->buffer.get()});
        stats->reused_index = 1;
        stats->h2d_bytes = add(stats->h2d_bytes, 8);
        stats->context_owned_device_bytes=c->owned; stats->observed_peak=stats->runtime_baseline; *out=result.release();
    });
    if (status && (started || status==CUGEO_GEOMETRY_CUDA_CANCELLED)) {
        cursor->state=status==CUGEO_GEOMETRY_CUDA_CANCELLED ? CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED : CUGEO_GEOMETRY_CUDA_CURSOR_FAILED; cursor->status=status;
    }
    *state=cursor->state; return status;
}
}
