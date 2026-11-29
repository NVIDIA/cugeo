// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"
#include "wkb_operand.hpp"
#include "region_union_workspace.hpp"
#include "../device/geometry_collect_groups.h"
#include "../device/segments/readback.h"

#include <cstdio>
#include <cstring>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {
[[noreturn]] void rejected(cugeo_geometry_cuda_status status, const char* subject, uint64_t row) {
    char text[192];
    std::snprintf(text, sizeof(text), "grouped collection %s %llu", subject,
                  static_cast<unsigned long long>(row));
    throw Failure(status, text);
}
}

cugeo_geometry_cuda_status geometry_collect_groups_device(void* context, void* resource,
    const cugeo_geometry_cuda_cuda_geometry_collect_groups_desc* request, void** out, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        auto* input = static_cast<Geometry*>(resource);
        const auto& in = *request;
        assurance(in.identity);
        require(in.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "a collection has unchecked validity");
        require(in.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "a collection output has one uniform label");
        require(input->identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM &&
                    in.identity.srid == input->identity.srid,
                CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, "collection members and output differ in SRID");
        require(in.cuda_context == c->context && in.device_ordinal == c->options.device_ordinal,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "collection context/device mismatch");
        require(in.group_offsets && reinterpret_cast<uintptr_t>(in.group_offsets) % 8 == 0 &&
                    in.group_offsets_bytes == mul(add(in.group_count, 1), 8),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "collection offset span/extent mismatch");
        device_span(c, in.group_offsets, in.group_offsets_bytes);
        stream_owner(c, in.producer_stream);
        Event ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        std::unique_ptr<Geometry> normalized;
        if (input->wkb) {
            normalized = wkb_operand(c, *input, nullptr, static_cast<CUstream>(c->stream), stats);
            input = normalized.get();
        }
        require(!input->import_failure,CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"WKB image of a non-normalized geometry");
        auto source = export_geometry_view(*input);
        ContextWorkspace workspace(c, stats);
        const auto groups=in.group_count;
        Buffer facts(c,mul(groups,sizeof(collect_groups::Facts)));
        auto* reduced=at<collect_groups::Facts>(facts,0);
        WkbImagePlan prepared;
        WkbImage image;
        std::unique_ptr<Buffer> storage;
        Drain pending{c};
        cugeo_geometry_cuda_cpp_wkb_summary summary{};
        uint64_t payload_bytes=0,claim_count=0,export_failure=0;
        {
            segments::Readback evidence(workspace);
            constexpr int kPayload=3, kClaims=4, kFailure=5, kSummary=6;
            static_assert(kSummary*sizeof(uint64_t)+sizeof(cugeo_geometry_cuda_cpp_wkb_summary)<=
                          segments::Readback::kWords*sizeof(uint64_t));
            auto* control=evidence.word(0);
            auto* summary_device=reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_summary*>(evidence.word(kSummary));
            launched(collect_groups::check(source,in.group_offsets,groups,control,summary_device,workspace),
                     "collection membership check failed");
            prepared=plan_wkb_image(c,*input,stats,true);
            launched(collect_groups::reduce(source,prepared.sizes,in.group_offsets,groups,reduced,
                                            control,summary_device,workspace),
                     "collection segmented reduction failed");
            launched(evidence.copy(kPayload,&prepared.evidence->total),"collection payload evidence failed");
            launched(evidence.copy(kClaims,&prepared.evidence->claims),"collection claims evidence failed");
            launched(evidence.copy(kFailure,&prepared.evidence->plan.failure),"collection export evidence failed");
            evidence.fetch();
            if (evidence[0]!=UINT64_MAX)
                rejected(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid offset position",evidence[0]);
            if (evidence[1]!=UINT64_MAX)
                rejected(CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"member is not XY Point..MultiPolygon at row",evidence[1]);
            if (evidence[2]!=UINT64_MAX)
                rejected(CUGEO_GEOMETRY_CUDA_CAPACITY,"WKB member count exceeds Uint32 in group",evidence[2]);
            uint64_t summary_words[(sizeof(summary)+7)/8]{};
            for (size_t i=0;i<sizeof(summary_words)/8;++i) summary_words[i]=evidence[kSummary+int(i)];
            std::memcpy(&summary,summary_words,sizeof(summary));
            payload_bytes=evidence[kPayload];claim_count=evidence[kClaims];export_failure=evidence[kFailure];
        }
        image=write_wkb_image(c,*input,stats,std::move(prepared),payload_bytes,
                             claim_count,export_failure,input->rings,input->vertices,true);
        const auto bytes=add(image.view.payload_bytes,mul(groups,9));
        require(bytes<=uint64_t(INT64_MAX),CUGEO_GEOMETRY_CUDA_CAPACITY,"collection exceeds Int64 WKB payload");
        Layout layout;
        const auto offsets = layout.slot(mul(add(groups, 1), 8)), payload = layout.slot(bytes),
                   states = layout.slot(groups), dimensions = layout.slot(groups),
                   families = layout.slot(groups), claims = layout.slot(image.view.nan_points_bytes);
        storage = std::make_unique<Buffer>(c, layout.bytes);
        cugeo_geometry_cuda_cpp_wkb_view view{};
        view.rows = groups;
        view.offsets = at<int64_t>(*storage, offsets);
        view.offsets_bytes = mul(add(groups, 1), 8);
        view.payload = bytes ? at<uint8_t>(*storage, payload) : nullptr;
        view.payload_bytes = bytes;
        summary.payload_bytes = bytes;
        view.states = groups ? at<uint8_t>(*storage, states) : nullptr;
        view.dimensions = groups ? at<uint8_t>(*storage, dimensions) : nullptr;
        view.families = groups ? at<uint8_t>(*storage, families) : nullptr;
        view.states_bytes = view.dimensions_bytes = view.families_bytes = groups;
        view.nan_points = image.view.nan_points_bytes ? at<uint64_t>(*storage, claims) : nullptr;
        view.nan_points_bytes = image.view.nan_points_bytes;
        launched(collect_groups::write(image.view,in.group_offsets,groups,reduced,view,workspace),
                 "collection assembly failed");
        workspace.drain();
        pending.settled();
        auto result=std::make_unique<Geometry>(std::move(storage),view,summary,in.identity);
        stats->kernel_launches+=workspace.launches;
        stats->primitive_calls+=workspace.primitive_calls;
        stats->output_count = groups;
        stats->retained_bytes = result->buffer->bytes;
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes(
            {&facts, image.buffer.get(), image.scratch.get(), image.ring_bytes.get(),
             normalized ? normalized->buffer.get() : nullptr});
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}
}
