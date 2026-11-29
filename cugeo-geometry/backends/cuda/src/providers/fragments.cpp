// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fragment_internal.hpp"
#include "primitive_bridge.hpp"
#include "point_windows.hpp"
#include "point_region_continuation.hpp"
#include "point_region_order.hpp"
namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_status index_info(void*,void* resource,cugeo_geometry_cuda_index_info* out,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] { auto* index=static_cast<Index*>(resource); out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        out->rows=index->rows; out->groups=index->groups; out->empty_parts=index->empty_parts;
        out->region_identity=public_identity(index->identity);
        out->key_version_hi=index->key_hi; out->key_version_lo=index->key_lo;
        out->retained_device_bytes=index->retained_bytes(); out->retained_host_bytes=retained_host_bytes(index); out->preparation_count=1; out->reuse_count=index->reuse_count;
        out->point_region_path.branch=index->point_region_branch;
        out->point_region_path.fallback_reason=index->point_region_fallback; });
}
cugeo_geometry_cuda_status execute_prepared(void* context,void* point_resource,void* index_resource,const cugeo_geometry_cuda_prepared_request* request,void* cancel,void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); auto* points=static_cast<Geometry*>(point_resource); auto* index=static_cast<Index*>(index_resource);
        Scope scope(c); const Prepared prepared(c,points,index,*request);
        PointWindows windows(c,stats,points);
        auto point_view=windows.view;
        if (prepared.domain.point_count && prepared.domain.region_count)
            point_region_path(prepared.view,false,&stats->point_region_path.branch,&stats->point_region_path.fallback_reason);
        const bool grouped=request->consumer==CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
        // CRS must match before delegation to preserve declared-domain NULL/EMPTY errors.
        if (grouped && prepared.domain.region_count && request->operation==CUGEO_GEOMETRY_CUDA_INTERSECTS &&
            point_view.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM &&
            prepared.view.regions.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM &&
            point_view.identity.srid==prepared.view.regions.identity.srid &&
            prepared.domain.point_begin==0 && prepared.domain.point_count==points->rows &&
            prepared.domain.region_begin==0 && prepared.domain.region_count==index->rows) {
            const auto status = grouped_counts(context, points, index_resource, cancel, out, stats, d);
            if (status) throw Failure(status,d ? d->message : "prepared Intersects execution failed");
            return;
        }
        windows.admit(prepared.domain.point_begin,prepared.domain.region_count ? prepared.domain.point_count : 0);
        const auto extent=grouped ? index->groups : request->left_count;
        submitted(cugeo_geometry_cuda_cpp_query_ready()); const auto pc=primitive_context(c);
        cugeo_geometry_cuda_primitive_request select{}; select.struct_size=sizeof(select); select.operation=CUGEO_GEOMETRY_CUDA_PRIMITIVE_SELECT_NONZERO_U64; select.count=extent;
        cugeo_geometry_cuda_primitive_requirements needs{}; primitive_check(cugeo_geometry_cuda_primitive_query(&pc,&select,&needs));
        stats->runtime_baseline=c->residency(); AllocationPlan plan(c,stats);
        std::unique_ptr<Result> result;
        if (grouped) result=make_result(c,CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS,index->groups);
        const auto baseline=std::min(c->options.point_tile,prepared.domain.point_count);
        // Point-to-Region consumers walk warp-cooperative groups of spatially
        // ordered Points, which share each candidate's BVH, part and edge loads;
        // Region-to-Point ones walk one lane per Point.
        const bool groups=request->operand_order==CUGEO_GEOMETRY_CUDA_POINT_REGION;
        const auto state_bytes=groups ? cugeo_geometry_cuda::fragments::kPointRegionGroupLaneBytes : cugeo_geometry_cuda_cpp_query_state_bytes();
        const auto group_work=point_region_proximity_work_quantum(c->options.work_per_launch);
        const auto lane_bytes=[&](uint64_t lanes) {
            return groups ? cugeo_geometry_cuda::fragments::point_region_group_storage_bytes(lanes) : mul(lanes,state_bytes);
        };
        Layout layout; const auto counters_offset=layout.slot(mul(extent,8)),selected_offset=layout.slot(mul(extent,8));
        const auto control_offset=layout.slot(sizeof(cugeo_geometry_cuda_query_control)),next_offset=layout.slot(sizeof(uint64_t));
        const auto state_offset=layout.slot(lane_bytes(baseline));
        const auto primitive_offset=layout.slot(needs.scratch_bytes);
        // Every window's Point order reuses these sort pages; they outlive the drain.
        Buffer scratch(c,layout.bytes); SortStorage order_pages; Drain drain{c};
        auto* counters=at<uint64_t>(scratch,counters_offset); auto* selected=at<uint64_t>(scratch,selected_offset);
        auto* control=at<cugeo_geometry_cuda_query_control>(scratch,control_offset); auto* next=at<uint64_t>(scratch,next_offset);
        auto* state=at<uint8_t>(scratch,state_offset);
        // The configured tile's lanes are the admitted floor; the step kernel's
        // resident capacity widens them when that optional state fits beside
        // the first decoded window, whose workspace every window reuses.
        windows.prepare(prepared.domain.point_begin,prepared.domain.region_count ? prepared.domain.point_count : 0);
        uint64_t resident=0; submitted(cugeo_geometry_cuda_cpp_query_resident_lanes(groups,&resident));
        const auto wide=(groups ? point_region_group_lane_rows : point_region_pair_lane_rows)(windows.size(prepared.domain.point_count),
            c->options.point_tile,resident,point_region_state_capacity_rows(c->cap(0),c->granularity,state_bytes));
        std::unique_ptr<Buffer> wide_states; auto lanes=baseline;
        if (wide>baseline) {
            try {
                wide_states=std::make_unique<Buffer>(c,lane_bytes(wide));
                state=static_cast<uint8_t*>(wide_states->address); lanes=wide;
            } catch (const Failure& failure) {
                if (failure.status!=CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
            }
        }
        stats->scratch_bytes=pin_bytes({&scratch,wide_states.get()}); stats->retained_bytes=retained_bytes(index,{result ? result->buffer.get() : nullptr}); stats->reused_index=1;
        submitted(cugeo_geometry_cuda_cpp_query_clear(counters,mul(extent,8),c->stream)); submitted(cugeo_geometry_cuda_cpp_query_reset(control,c->stream));
        preflight(c,&point_view,prepared,*request,control,cancel,stats);
        // Launches between host progress reads double within a window, up to
        // kPointRegionMaxLaunchesPerCheckpoint. The next window starts from
        // the launches that ran before this window's final read, which all
        // found work, so a lighter window idles at most that many launches
        // and the window after it starts from one.
        uint64_t window_launches=1;
        for (uint64_t offset=0;offset<prepared.domain.point_count && prepared.domain.region_count;) {
            const auto base=prepared.domain.point_begin+offset;
            checkpoint(cancel); const auto n=windows.next(base,prepared.domain.point_count-offset); point_view=windows.view;
            const auto active=groups ? lanes : std::min(lanes,n);
            auto window=prepared; window.domain.point_begin=base; window.domain.point_count=n;
            PointOrder order;
            if (groups) {
                order=build_point_order(c,&point_view,window,lanes,order_pages,stats,{&scratch,wide_states.get()});
                stats->scratch_bytes=std::max(stats->scratch_bytes,order.peak_pin_bytes);
            }
            submitted(groups ? cugeo_geometry_cuda_cpp_query_groups_park(state,active,c->stream) : cugeo_geometry_cuda_cpp_query_lanes_idle(state,active,c->stream)); ++stats->kernel_launches;
            submitted(cugeo_geometry_cuda_cpp_query_clear(next,sizeof(uint64_t),c->stream));
            cugeo_geometry_cuda_query_control host{}; host.pending=1;
            uint64_t batch=window_launches,launched=0,before_final=0;
            while (host.pending) {
                for (uint64_t launch=0;launch<batch;++launch) {
                    checkpoint(cancel);
                    submitted(groups ? cugeo_geometry_cuda_cpp_query_groups_step(&point_view,&prepared.view,&window.domain,prepared.domain.point_begin,request->operation,
                                           request->consumer,active,group_work,state,order.layout(),next,counters,control,c->stream)
                                     : cugeo_geometry_cuda_cpp_query_lanes_step(&point_view,&prepared.view,&prepared.domain,base,n,active,request->operation,
                                           request->consumer,c->options.work_per_launch,state,next,counters,control,c->stream));
                    ++stats->kernel_launches;
                }
                before_final=launched; launched+=batch; host=read_control(c,control,stats);
                batch=std::min(kPointRegionMaxLaunchesPerCheckpoint,batch*2);
            }
            window_launches=std::clamp<uint64_t>(before_final,1,kPointRegionMaxLaunchesPerCheckpoint);
            offset+=n;
        }
        // The result is admitted after traversal (its final progress read
        // drained the stream), with the room the wide state, sort pages and
        // Point window held.
        wide_states.reset(); order_pages=SortStorage{}; windows.release();
        if (request->consumer==CUGEO_GEOMETRY_CUDA_NOT_EXISTS && extent) {
            checkpoint(cancel); submitted(cugeo_geometry_cuda_cpp_query_invert(counters,extent,c->stream)); ++stats->kernel_launches;
        }
        select.input={counters,mul(extent,8)}; select.output={selected,mul(extent,8)}; select.values_output={&control->output_count,8};
        checkpoint(cancel); uint32_t unused=0; primitive_check(cugeo_geometry_cuda_primitive_execute(&pc,&select,{at<uint8_t>(scratch,primitive_offset),needs.scratch_bytes},&unused));
        ++stats->primitive_calls; stats->primitive_scratch_bytes=needs.scratch_bytes;
        if (grouped && index->groups) { checkpoint(cancel); submitted(cugeo_geometry_cuda_cpp_query_assemble(&prepared.view,selected,counters,&control->output_count,
            static_cast<int64_t*>(result->values),result->validity,result->counts,c->stream)); ++stats->kernel_launches; }
        const auto host=read_control(c,control,stats); checkpoint(cancel);
        if (!grouped) {
            result=make_result(c,CUGEO_GEOMETRY_CUDA_RESULT_SELECTION,host.output_count);
            const auto* source_rows=request->operand_order==CUGEO_GEOMETRY_CUDA_REGION_POINT ? prepared.view.source_rows : nullptr;
            checkpoint(cancel); submitted(cugeo_geometry_cuda_cpp_query_selection(selected,host.output_count,request->left_offset,source_rows,static_cast<uint64_t*>(result->values),c->stream));
            if (host.output_count) ++stats->kernel_launches;
            stats->retained_bytes=retained_bytes(index,{result->buffer.get()});
        }
        require(host.output_count<=result->capacity,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"fragment output count exceeds admitted capacity");
        check(cugeo_geometry_cuda_rt_runtime_copy(result->device_count, &control->output_count, 8, 3, c->stream));
        drain.retire();
        stats->d2d_bytes = add(stats->d2d_bytes, 8);
        result->length=host.output_count; stats->output_count=host.output_count; stats->candidate_pairs=host.candidates;
        stats->refinement_pairs=host.refinements; stats->matched_pairs=host.matches;
        stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&scratch}); stats->observed_peak=c->observed_residency();
        record_index_reuse(index);
        *out=result.release();
    });
}
}
