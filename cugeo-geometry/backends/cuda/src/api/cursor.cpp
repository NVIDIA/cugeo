// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "request_metadata.hpp"
#include <algorithm>
struct cugeo_geometry_cuda_pair_cursor {
    std::atomic<uint64_t> refs{1};
    cugeo_geometry_cuda_context* owner;
    cugeo_geometry_cuda_geometry* points;
    cugeo_geometry_cuda_index* index;
    const cugeo_geometry_cuda_provider_table* provider;
    void* state=nullptr;
    void* cancel=nullptr;
    bool reserved=false,requested=false;
    std::mutex next_mutex,completion_mutex;
    uint32_t phase=CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
    cugeo_geometry_cuda_status terminal_status=CUGEO_GEOMETRY_CUDA_SUCCESS;
    uint64_t batches=0,emitted=0;
    uint32_t branch=CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_NONE,fallback_reason=CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE;
    uint64_t requested_pair_capacity=0,effective_pair_capacity=0,maximum_emitted_page_rows=0;
    uint64_t candidates=0,refinements=0,exact_matches=0,cursor_launches=0,edge_visits=0,edge_skips=0;
    cugeo_geometry_cuda_pair_cursor(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* p,cugeo_geometry_cuda_index* i):owner(c),points(p),index(i),provider(c->provider) {
        cugeo_geometry_cuda_context_retain(c); cugeo_geometry_cuda_geometry_retain(p); cugeo_geometry_cuda_index_retain(i);
    }
    ~cugeo_geometry_cuda_pair_cursor() {
        { std::lock_guard<std::mutex> lock(owner->mutex);
          if (state) provider->cursor_destroy(owner->state,state);
          if (cancel) provider->cancel_destroy(cancel);
          if (reserved) provider->host_release(owner->state,sizeof(*this)); }
        // Public Resource destructors acquire the context mutex themselves.
        cugeo_geometry_cuda_index_release(index); cugeo_geometry_cuda_geometry_release(points); cugeo_geometry_cuda_context_release(owner);
    }
};
extern "C" void cugeo_geometry_cuda_pair_cursor_retain(cugeo_geometry_cuda_pair_cursor* p) { retain(p); }
extern "C" void cugeo_geometry_cuda_pair_cursor_release(cugeo_geometry_cuda_pair_cursor* p) { release(p); }
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_create(cugeo_geometry_cuda_context* c,cugeo_geometry_cuda_geometry* points,cugeo_geometry_cuda_index* index,const cugeo_geometry_cuda_prepared_request* request,cugeo_geometry_cuda_pair_cursor** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        prepared_metadata(c,points,index,request,true); stats_init(stats);
        require(out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing cursor output");
        auto cursor=std::make_unique<cugeo_geometry_cuda_pair_cursor>(c,points,index); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats); cugeo_geometry_cuda_status status;
        { std::lock_guard<std::mutex> lock(c->mutex);
          status=c->provider->host_reserve(c->state,sizeof(*cursor),d);
          if (!status) {
              cursor->reserved=true; cursor->cancel=c->provider->cancel_create();
              if (!cursor->cancel) { diagnostic(d,CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED,"cursor cancellation allocation failed"); status=CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED; }
              else status=c->provider->cursor_create(c->state,points->state,index->state,request,cursor->cancel,&cursor->state,&cursor->phase,&s,d);
          } }
        stats_copy(stats,s); if (status) return status;
        cursor->branch=s.point_region_path.branch; cursor->fallback_reason=s.point_region_path.fallback_reason;
        cursor->cursor_launches=s.kernel_launches; *out=cursor.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_next(cugeo_geometry_cuda_pair_cursor* cursor,uint64_t capacity,cugeo_geometry_cuda_result** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) {
    if (out) *out=nullptr;
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(cursor && out,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing cursor or batch output"); stats_init(stats);
        require(capacity,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"pair batch capacity must be positive");
        std::lock_guard<std::mutex> serial(cursor->next_mutex);
        { std::lock_guard<std::mutex> finish(cursor->completion_mutex);
          require(cursor->phase!=CUGEO_GEOMETRY_CUDA_CURSOR_FAILED && cursor->phase!=CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED,cursor->terminal_status,"cursor is terminal; complete pair bag is unavailable");
          if (cursor->requested) { cursor->phase=CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED; cursor->terminal_status=CUGEO_GEOMETRY_CUDA_CANCELLED;
              diagnostic(d,CUGEO_GEOMETRY_CUDA_CANCELLED,"pair cursor cancelled"); return CUGEO_GEOMETRY_CUDA_CANCELLED; }
        }
        auto result=std::make_unique<cugeo_geometry_cuda_result>(cursor->owner); cugeo_geometry_cuda_stats s=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        require(cursor->provider->result_info,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider does not expose pair-page capacity");
        cugeo_geometry_cuda_status status; uint32_t phase=CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
        cugeo_geometry_cuda_result_info result_info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
        { std::lock_guard<std::mutex> lock(cursor->owner->mutex);
          status=cursor->provider->cursor_next(cursor->owner->state,cursor->state,capacity,&result->state,&phase,&s,d);
          if (!status) status=cursor->provider->result_info(cursor->owner->state,result->state,&result_info,d); }
        stats_copy(stats,s);
        { std::lock_guard<std::mutex> finish(cursor->completion_mutex);
          if (cursor->requested) { cursor->phase=CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED; cursor->terminal_status=CUGEO_GEOMETRY_CUDA_CANCELLED;
              diagnostic(d,CUGEO_GEOMETRY_CUDA_CANCELLED,"pair cursor cancelled; submitted work drained"); return CUGEO_GEOMETRY_CUDA_CANCELLED; }
          cursor->phase=phase;
          if (phase==CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED || phase==CUGEO_GEOMETRY_CUDA_CURSOR_FAILED) cursor->terminal_status=status;
          if (status) return status;
          if (cursor->batches==UINT64_MAX || s.output_count>UINT64_MAX-cursor->emitted) {
              cursor->phase=CUGEO_GEOMETRY_CUDA_CURSOR_FAILED; cursor->terminal_status=CUGEO_GEOMETRY_CUDA_CAPACITY;
              diagnostic(d,CUGEO_GEOMETRY_CUDA_CAPACITY,"cumulative cursor progress exceeds uint64 capacity"); return CUGEO_GEOMETRY_CUDA_CAPACITY;
          }
          auto fits=[](uint64_t total,uint64_t increment) { return increment<=UINT64_MAX-total; };
          if (!fits(cursor->candidates,s.candidate_pairs) || !fits(cursor->refinements,s.refinement_pairs) ||
              !fits(cursor->exact_matches,s.matched_pairs) || !fits(cursor->cursor_launches,s.kernel_launches) ||
              !fits(cursor->edge_visits,s.edge_visits) || !fits(cursor->edge_skips,s.edge_skips)) {
              cursor->phase=CUGEO_GEOMETRY_CUDA_CURSOR_FAILED; cursor->terminal_status=CUGEO_GEOMETRY_CUDA_CAPACITY;
              diagnostic(d,CUGEO_GEOMETRY_CUDA_CAPACITY,"cumulative cursor telemetry exceeds uint64 capacity"); return CUGEO_GEOMETRY_CUDA_CAPACITY;
          }
          if (cursor->branch!=s.point_region_path.branch || cursor->fallback_reason!=s.point_region_path.fallback_reason) {
              cursor->phase=CUGEO_GEOMETRY_CUDA_CURSOR_FAILED; cursor->terminal_status=CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
              diagnostic(d,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"prepared point-region path changed during cursor execution"); return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
          }
          require(result_info.capacity<=capacity,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"provider pair-page capacity exceeds request");
          const auto effective=result_info.capacity;
          if (effective) {
              cursor->requested_pair_capacity=std::max(cursor->requested_pair_capacity,capacity);
              cursor->effective_pair_capacity=std::max(cursor->effective_pair_capacity,effective);
          }
          cursor->maximum_emitted_page_rows=std::max(cursor->maximum_emitted_page_rows,s.output_count);
          cursor->candidates+=s.candidate_pairs; cursor->refinements+=s.refinement_pairs;
          cursor->exact_matches+=s.matched_pairs; cursor->cursor_launches+=s.kernel_launches;
          cursor->edge_visits+=s.edge_visits; cursor->edge_skips+=s.edge_skips;
          ++cursor->batches; cursor->emitted+=s.output_count; *out=result.release(); return CUGEO_GEOMETRY_CUDA_SUCCESS; }
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_cancel(cugeo_geometry_cuda_pair_cursor* cursor,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(cursor,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing cursor"); std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        if (cursor->phase==CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) { cursor->requested=true; cursor->provider->cancel_request(cursor->cancel); }
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_get_info(cugeo_geometry_cuda_pair_cursor* cursor,cugeo_geometry_cuda_pair_cursor_info* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(cursor,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing cursor"); descriptor(out);
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        out->state=cursor->phase; out->terminal_status=cursor->terminal_status;
        out->batches=cursor->batches; out->emitted_rows=cursor->emitted;
        out->submitted_launches=cursor->provider->cancel_progress(cursor->cancel); return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_get_telemetry(cugeo_geometry_cuda_pair_cursor* cursor,cugeo_geometry_cuda_pair_cursor_telemetry* out,cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d,[&]() -> cugeo_geometry_cuda_status {
        require(cursor,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing cursor"); descriptor(out);
        require(cursor->provider->index_info,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"provider does not expose prepared-index telemetry");
        cugeo_geometry_cuda_index_info index_info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_index_info);
        { std::lock_guard<std::mutex> lock(cursor->owner->mutex);
          const auto status=cursor->provider->index_info(cursor->owner->state,cursor->index->state,&index_info,d);
          if (status) return status;
          if (cursor->provider->cursor_point_order)
              cursor->provider->cursor_point_order(cursor->owner->state,cursor->state,&out->point_order_pages,&out->point_order_declines); }
        std::lock_guard<std::mutex> finish(cursor->completion_mutex);
        out->branch=cursor->branch; out->fallback_reason=cursor->fallback_reason;
        out->index_preparation_count=index_info.preparation_count; out->retained_index_bytes=index_info.retained_device_bytes;
        out->index_reuse_count=index_info.reuse_count; out->requested_pair_capacity=cursor->requested_pair_capacity;
        out->effective_pair_capacity=cursor->effective_pair_capacity; out->maximum_emitted_page_rows=cursor->maximum_emitted_page_rows;
        out->candidate_pairs=cursor->candidates; out->refinement_pairs=cursor->refinements;
        out->exact_match_pairs=cursor->exact_matches; out->emitted_pairs=cursor->emitted;
        out->cursor_launches=cursor->cursor_launches; out->edge_visits=cursor->edge_visits; out->edge_skips=cursor->edge_skips;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
