// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pair_rows.hpp"
#include "../device/selected_relate.h"
#include <exception>

namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_status evaluate_selected_relate_device(void* context,void* lresource,void* rresource,
    const cugeo_geometry_cuda_relate_request* request,const cugeo_geometry_cuda_cuda_region_pair_selection_desc* selection,
    void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    if (out) *out=nullptr;
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); Scope scope(c);
        auto* left=static_cast<Geometry*>(lresource);
        auto* right=static_cast<Geometry*>(rresource);
        const auto& in=*selection;
        const auto bytes=mul(in.count,8);
        require(in.left_rows_bytes==bytes && in.right_rows_bytes==bytes &&
                reinterpret_cast<uintptr_t>(in.left_rows)%8==0 &&
                reinterpret_cast<uintptr_t>(in.right_rows)%8==0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid relation map span/alignment");
        require(in.cuda_context==c->context && in.device_ordinal==c->options.device_ordinal,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"relation selection context/device mismatch");
        device_span(c,in.left_rows,bytes); device_span(c,in.right_rows,bytes);
        stream_owner(c,in.producer_stream);
        Event ready; driver(cuEventRecord(ready.value,in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
        Drain completion{c};
        cugeo_geometry_cuda_stats local=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        const bool sample=stats!=nullptr; if (!stats) stats=&local;
        stats->runtime_baseline=sample ? c->residency() : 0;
        AllocationPlan plan(c,stats);
        Buffer control(c,sizeof(cugeo_geometry_cuda_relate_control));
        std::unique_ptr<Result> result;
        std::exception_ptr allocation_failure;
        try { result=make_result(c,request->result_kind,in.count); }
        catch (...) { allocation_failure=std::current_exception(); }
        cugeo_geometry_cuda_relate_control host{~0ull,~0ull};
        Drain evaluated{c};
        auto source=[](const Geometry& g) {
            cugeo_geometry_cuda_relate_source s{};
            s.point=g.kind==CUGEO_GEOMETRY_CUDA_POINT;
            s.srid=g.identity.srid;
            s.rows=g.rows;
            s.region=geometry::region_view(g.zones);
            s.coordinates=s.point ? g.points.coordinates : g.zones.coordinates;
            s.states=s.point ? g.points.states : g.zones.states;
            s.dimensions=s.point ? g.points.dimensions : g.zones.dimensions;
            s.operand_rows=s.point ? g.points.operand_rows : g.zones.operand_rows;
            return s;
        };
        if (in.count) {
            launched(cugeo_geometry_cuda_cpp_selected_relate(source(*left),source(*right),*request,
                in.left_rows,in.right_rows,in.count,result ? static_cast<uint8_t*>(result->values) : nullptr,
                result ? result->validity : nullptr,result ? result->validity_bitmap : nullptr,
                static_cast<cugeo_geometry_cuda_relate_control*>(control.address),c->stream),"relation evaluation failed");
            ++stats->kernel_launches;
            download(c,&host,control.address,sizeof(host));
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(host)); ++stats->scalar_reads;
        }
        evaluated.retire(); completion.settled();
        pair_row_failure(host.bad_key,"occurrence","left","right");
        if (allocation_failure) std::rethrow_exception(allocation_failure);
        require(host.error==~0ull || host.error%4!=2,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"selected relation SRIDs differ");
        require(host.error==~0ull,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"selected relation requires finite XY Point/Point or Point/polygonal topology");
        result->length=in.count;
        stats->output_count=in.count; stats->retained_bytes=pin_bytes({result->buffer.get()});
        stats->scratch_bytes=control.bytes; stats->context_owned_device_bytes=c->owned;
        stats->observed_peak=sample ? c->observed_residency() : 0;
        *out=result.release();
    });
}
}
