// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the provider side of cugeo_geometry_cuda_geometry_wkb_states_device: output
// checks, one scratch allocation, the state scan, the failure summary, the
// second scan of CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED and the report.
// Does not own: the column checks, the split of malformed records from
// capability and CRS rejections and the diagnostic text shared with the
// decoder (wkb:: in cuda_cpp.cpp), the kernels (io/wkb_states.cu,
// io/wkb_decode.cu) or the public boundary (api/wkb_states.cpp).
#include "cuda_cpp_internal.hpp"
#include "../io/wkb_states.h"
#include <cuda.h>

#include <cstdio>
#include <memory>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
struct ProducerEvent {
    CUevent value=nullptr;
    ProducerEvent() { driver(cuEventCreate(&value,CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() { if (value) cuEventDestroy(value); }
};
}

cugeo_geometry_cuda_status geometry_wkb_states(void* context,const cugeo_geometry_cuda_cuda_wkb_column_desc* input,
                                 const cugeo_geometry_cuda_cuda_wkb_states_desc* out,cugeo_geometry_cuda_stats* stats,
                                 cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d,[&] {
        auto* c=static_cast<Context*>(context); Scope scope(c);
        const uint32_t offset_width=wkb::validate_column(c,input,false);
        const auto rows=input->rows;
        require(out->row_states ? out->row_states_bytes==rows : !out->row_states_bytes && !rows,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB row states span/extent mismatch");
        require(out->row_families ? out->row_families_bytes==rows : !out->row_families_bytes,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"WKB row families span/extent mismatch");
        if (out->row_states) device_span(c,out->row_states,rows);
        if (out->row_families) device_span(c,out->row_families,rows);
        wkb::disjoint_from_column(input,{out->row_states,out->row_states_bytes},"WKB row states overlap an input span");
        wkb::disjoint_from_column(input,{out->row_families,out->row_families_bytes},
                                  "WKB row families overlap an input span");
        ProducerEvent ready; driver(cuEventRecord(ready.value,input->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
        stats->runtime_baseline=c->residency();
        AllocationPlan allocation(c,stats);

        // [status | failure summary | its CUB temp | row statuses unless the
        // caller supplies them | under CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED, the second
        // scan's row statuses].
        const bool admit=(input->flags&CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED)!=0;
        uint64_t reduce_bytes=0;
        launched(cugeo_geometry_cuda_cpp_wkb_failure_scratch(rows,&reduce_bytes,c->stream), "WKB failure-summary query failed");
        Layout layout;
        const auto status_offset=layout.slot(sizeof(cugeo_geometry_cuda_cpp_wkb_status));
        const auto failures_offset=layout.slot(sizeof(cugeo_geometry_cuda_cpp_wkb_failures));
        const auto reduce_offset=layout.slot(reduce_bytes);
        const auto row_status_offset=input->row_status ? 0 : layout.slot(rows);
        const auto admitted_status_offset=admit ? layout.slot(rows) : 0;
        Buffer scratch(c,layout.bytes);
        auto* status=at<cugeo_geometry_cuda_cpp_wkb_status>(scratch,status_offset);
        auto* row_status=input->row_status ? input->row_status : at<uint8_t>(scratch,row_status_offset);
        struct Evidence { cugeo_geometry_cuda_cpp_wkb_status status; cugeo_geometry_cuda_cpp_wkb_failures failures; };
        auto scan=[&](const uint8_t* validity,uint64_t validity_bit_offset,uint8_t* statuses) {
            Evidence evidence{};
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_wkb_status_init(status,c->stream,&stats->kernel_launches),
                     "WKB status initialization failed");
            launched(cugeo_geometry_cuda_cpp_wkb_scan_states(input->payload,input->payload_bytes,input->offsets,offset_width,
                         validity,validity_bit_offset,rows,input->identity.srid,
                         input->flags | (input->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? CUGEO_GEOMETRY_CUDA_CPP_WKB_PER_VALUE_SRID : 0u),status,statuses,
                         out->row_states,out->row_families,input->row_srid,c->stream,&stats->kernel_launches),
                     "WKB state scan launch failed");
            auto* failures=at<cugeo_geometry_cuda_cpp_wkb_failures>(scratch,failures_offset);
            launched(cugeo_geometry_cuda_cpp_wkb_summarize_failures(input->payload,input->offsets,offset_width,statuses,rows,
                         failures,at<uint8_t>(scratch,reduce_offset),reduce_bytes,c->stream,
                         &stats->primitive_calls),
                     "WKB failure summary failed");
            download(c,&evidence.status,status,sizeof(evidence.status));
            download(c,&evidence.failures,failures,sizeof(evidence.failures));
            drain.retire();
            stats->d2h_bytes=add(stats->d2h_bytes,sizeof(evidence));stats->scalar_reads=add(stats->scalar_reads,2);
            return evidence;
        };
        auto evidence=scan(input->validity,input->validity_bit_offset,row_status);
        auto reported=evidence.failures;
        std::unique_ptr<Buffer> admitted;
        if (evidence.failures.failed_rows && admit) {
            // The rows malformed input rejected scan again as NULL rows, so
            // the states and facts are those of the column with their
            // validity cleared; a capability or CRS rejection fails that
            // scan. The caller's row_status keeps every row's own status.
            const auto rejected=evidence.failures;
            const auto message=wkb::message(rejected);
            admitted=std::make_unique<Buffer>(c,mul(add(rows,31)/32,4));
            {
                Drain admit_drain{c};
                launched(cugeo_geometry_cuda_cpp_wkb_admitted_validity(input->validity,input->validity_bit_offset,row_status,
                             rows,wkb::malformed_statuses(),at<uint32_t>(*admitted,0),c->stream,
                             &stats->kernel_launches),
                         "WKB admitted validity failed");
                admit_drain.retire();
            }
            evidence=scan(at<uint8_t>(*admitted,0),0,at<uint8_t>(scratch,admitted_status_offset));
            reported=evidence.failures.failed_rows ? evidence.failures : rejected;
            if (!evidence.failures.failed_rows && d) std::snprintf(d->message,sizeof(d->message),"%s",message.c_str());
        }
        if (auto* report=input->report) {
            report->row_statuses_final=1;report->first_failure_status=reported.first_status;
            report->failed_rows=reported.failed_rows;
            report->first_failure_row=reported.failed_rows ? reported.first_row : 0;
            report->first_failure_family=reported.first_family;
            wkb::report_facts(report,evidence.status,evidence.status.family_mask);
        }
        if (evidence.failures.failed_rows) wkb::reject(evidence.failures);
        stats->scratch_bytes=pin_bytes({&scratch,admitted.get()});
        stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&scratch,admitted.get()});
        stats->observed_peak=c->observed_residency();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
void owned_span(const Buffer& storage,const void* pointer,uint64_t bytes,uint64_t alignment) {
    if (!bytes) return;
    require(pointer,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing private WKB span");
    const auto address=reinterpret_cast<uintptr_t>(pointer),base=reinterpret_cast<uintptr_t>(storage.address);
    require(address%alignment==0 && address>=base && address-base<=storage.logical_bytes &&
                bytes<=storage.logical_bytes-(address-base),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"private WKB span/extent mismatch");
}
void wkb_spans(Context* c,const Buffer& storage,const cugeo_geometry_cuda_cpp_wkb_view& v) {
    require(storage.owner==c,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"private WKB storage belongs to another context");
    require(v.payload_bytes<=uint64_t(INT64_MAX),CUGEO_GEOMETRY_CUDA_CAPACITY,"private WKB exceeds Int64 extent");
    require(v.offsets_bytes==mul(add(v.rows,1),8) && v.states_bytes==v.rows &&
                v.dimensions_bytes==v.rows && v.families_bytes==v.rows && v.nan_points_bytes%8==0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"private WKB named extent differs");
    owned_span(storage,v.offsets,v.offsets_bytes,8);
    owned_span(storage,v.payload,v.payload_bytes,1);
    owned_span(storage,v.states,v.states_bytes,1);
    owned_span(storage,v.dimensions,v.dimensions_bytes,1);
    owned_span(storage,v.families,v.families_bytes,1);
    owned_span(storage,v.nan_points,v.nan_points_bytes,8);
}
}

cugeo_geometry_cuda_cpp_wkb_summary validate_wkb(Context* c,const Buffer& storage,const cugeo_geometry_cuda_cpp_wkb_view& view,int32_t srid,
    cugeo_geometry_cuda_stats* stats,bool internal) {
    try { wkb_spans(c,storage,view); }
    catch (const Failure&) {
        if (internal) throw Failure(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"private WKB output named spans differ");
        throw;
    }
    Buffer scratch(c,sizeof(cugeo_geometry_cuda_cpp_wkb_validation));
    auto* packet=static_cast<cugeo_geometry_cuda_cpp_wkb_validation*>(scratch.address);
    cugeo_geometry_cuda_cpp_wkb_validation evidence{};
    {
        Drain drain{c};
        launched(cugeo_geometry_cuda_cpp_wkb_validate(view,srid,packet,c->stream,&stats->kernel_launches),
                 "private WKB validation launch failed");
        download(c,&evidence,packet,sizeof(evidence));
        drain.retire();
    }
    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(evidence));++stats->scalar_reads;
    require(!evidence.malformed,internal ? CUGEO_GEOMETRY_CUDA_DEVICE_ERROR : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "private WKB structure or producer facts differ");
    require(!evidence.crs_mismatch,internal ? CUGEO_GEOMETRY_CUDA_DEVICE_ERROR : CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
            "private WKB root SRID differs from identity");
    stats->scratch_bytes=scratch.bytes;
    return evidence.summary;
}

std::unique_ptr<Geometry> make_wkb(Context* c,std::unique_ptr<Buffer>& storage,
    cugeo_geometry_cuda_cpp_wkb_view view,const cugeo_geometry_cuda_geometry_identity& identity,
    CUstream producer_stream,cugeo_geometry_cuda_stats* stats) {
    require(bool(storage),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing private WKB storage");
    assurance(identity);stream_owner(c,producer_stream);
    if (!c->allocation_plan) stats->runtime_baseline=c->residency();
    AllocationPlan allocation(c,stats);
    Event ready;
    driver(cuEventRecord(ready.value,producer_stream));
    driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
    const auto summary=validate_wkb(c,*storage,view,identity.srid,stats);
    auto result=std::make_unique<Geometry>(std::move(storage),view,summary,identity);
    stats->retained_bytes=result->buffer->bytes;stats->output_count=view.rows;
    stats->context_owned_device_bytes=c->owned;stats->observed_peak=c->observed_residency();
    return result;
}
}
