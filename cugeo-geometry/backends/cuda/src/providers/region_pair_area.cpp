// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the cuda_cpp provider side of
// cugeo_geometry_cuda_measure_region_pair_areas_device: row, span and owner validation,
// the composition of the region-pair passes (row validation and source
// areas) with the overlay operation's intersection areas on the context
// stream, failure attribution to the lowest failing pair position, and
// publication of the pair areas.
// Does not own: the public boundary (api/region_pair_area.cpp), the
// region-pair passes (device/region_pair_area.cu), the overlap areas
// (device/region_overlay_areas.cu) or the engine (device/region_union.cu).

#include "srid_labels.hpp"

#include "../device/region_overlay.h"
#include "../device/region_pair_area.h"
#include "../device/segments/readback.h"
#include "../geometry/zones_view.h"
#include "region_union_workspace.hpp"

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

namespace ov = cugeo_geometry_cuda::overlay;
namespace pa = cugeo_geometry_cuda::pair_area;

struct ProducerEvent {
    CUevent value=nullptr;
    ProducerEvent() { driver(cuEventCreate(&value,CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() { if (value) cuEventDestroy(value); }
};

[[noreturn]] void invalid_row(const char* side,uint64_t position,uint64_t row) {
    char message[192]{};
    std::snprintf(message,sizeof(message),
        "selected %s region row %llu at position %llu is outside the geometry extent",
        side,static_cast<unsigned long long>(row),
        static_cast<unsigned long long>(position));
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,message);
}

[[noreturn]] void crs_mismatch(uint64_t position,int32_t left,int32_t right) {
    char message[224]{};
    std::snprintf(message,sizeof(message),
        "ST_Intersection area pair at position %llu has mixed SRID geometries (Region, %d) != (Region, %d)",
        static_cast<unsigned long long>(position),left,right);
    throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,message);
}

// The engine's failure of the pair at `position` (one that even the
// snap-rounding noder fails): an invalid operand, a row outside the exact
// predicates' range, or one whose snap-rounded curves still fail; none is
// implemented.
[[noreturn]] void overlay_failure(uint64_t position,uint32_t failure) {
    char message[320]{};
    const auto at=static_cast<unsigned long long>(position);
    switch (failure) {
    case region_union::kInvalidOperand:
        std::snprintf(message,sizeof(message),
            "exact region intersection area at pair position %llu received invalid polygon "
            "topology (%s)",at,failure_reason(failure));
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED,message);
    case region_union::kNumericRange:
        std::snprintf(message,sizeof(message),
            "exact region intersection area at pair position %llu is outside the supported "
            "numeric domain (%s)",at,failure_reason(failure));
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,message);
    default:
        std::snprintf(message,sizeof(message),
            "exact region intersection area at pair position %llu requires unsupported topology "
            "reconstruction (%s, even snap-rounded)",at,
            failure_reason(failure));
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION,message);
    }
}

uint64_t selected_row(Context* c,const uint64_t* rows,uint64_t position,
                      cugeo_geometry_cuda_stats* stats) {
    uint64_t row=UINT64_MAX;
    download(c,&row,rows+position,sizeof(row));synchronize(c);
    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(row));
    stats->scalar_reads=add(stats->scalar_reads,1);
    return row;
}

}  // namespace

cugeo_geometry_cuda_status measure_region_pair_areas_device(
    void* context,void* left_resource,void* right_resource,
    const cugeo_geometry_cuda_cuda_region_pair_selection_desc* selection,void** out,
    cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic,[&] {
        auto* c=static_cast<Context*>(context);
        auto* left=static_cast<Geometry*>(left_resource);
        auto* right=static_cast<Geometry*>(right_resource);
        Scope scope(c);
        const bool areas_only=(selection->flags&CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY)!=0;
        launched(pa::ready(), "region pair area kernel readiness check failed");
        require(selection->device_ordinal==c->options.device_ordinal &&
                    selection->cuda_context==c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"region pair selection context/device mismatch");
        stream_owner(c,selection->producer_stream);
        const auto row_bytes=mul(selection->count,8);
        require(selection->left_rows_bytes==row_bytes &&
                    selection->right_rows_bytes==row_bytes,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"region pair row-ID span/extent mismatch");
        require(!selection->count || (selection->left_rows && selection->right_rows),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing region pair row-ID span");
        require(!selection->left_rows ||
                    reinterpret_cast<uintptr_t>(selection->left_rows)%8==0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned left region row-ID span");
        require(!selection->right_rows ||
                    reinterpret_cast<uintptr_t>(selection->right_rows)%8==0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned right region row-ID span");
        device_span(c,selection->left_rows,selection->left_rows_bytes);
        device_span(c,selection->right_rows,selection->right_rows_bytes);

        ProducerEvent ready;driver(cuEventRecord(ready.value,selection->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));

        stats->runtime_baseline=c->residency();AllocationPlan plan(c,stats);
        auto result=make_result(c,CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS,selection->count);
        stats->candidate_pairs=selection->count;
        if (!selection->count) {
            result->length=0;stats->output_count=0;
            stats->retained_bytes=result->buffer->bytes;
            stats->context_owned_device_bytes=c->owned;
            stats->observed_peak=c->observed_residency();
            *out=result.release();
            return;
        }

        const uint64_t count=selection->count;
        Operands operands(c, stats);
        operands.pairs(left, right, count, selection->left_rows, selection->right_rows, 0, 1, 0, 1, nullptr,
                       selection->producer_stream, false, true,false,CUGEO_GEOMETRY_CUDA_REGION,CUGEO_GEOMETRY_CUDA_REGION);
        const pa::Pairs pairs{geometry::column_of(operands.zones(left)),geometry::column_of(operands.zones(right)),
                              selection->left_rows,selection->right_rows,count,left==right,
                              left->zones.identity.srid,right->zones.identity.srid};
        uint64_t cache_bytes=0;
        const int cache_status=pa::cache_bytes(pairs,&cache_bytes);
        require(cache_status!=pa::kCacheOverflow,
                CUGEO_GEOMETRY_CUDA_CAPACITY,"region pair area row cache byte/count overflow");
        launched(cache_status,"region pair area row cache query failed");
        ContextWorkspace workspace(c,stats);
        const pa::Columns columns{static_cast<uint64_t*>(result->values),result->right_rows,
                                  result->area1,result->area2,result->overlap,
                                  result->area1_validity,result->area2_validity,
                                  result->overlap_validity};
        uint64_t launches=0;
        uint64_t fault=pa::kNoFault;
        ov::AreaOutcome outcome;
        {
            Drain drain{c};
            // The scan's first fault shares the overlap's readback block.
            constexpr int kFault=ov::kFactsWords;
            segments::Readback read(workspace);
            void* cache=workspace.allocate(cache_bytes);
            launched(read.fill(kFault,1,0xff), "region pair area scan launch failed");
            launched(pa::scan(pairs,cache,cache_bytes,columns,read.word(kFault),areas_only,
                                  workspace.stream,&launches),
                     "region pair area scan launch failed");
            workspace.release(cache);
            auto overlap=[&](uint64_t rows) {
                const ov::Operands operands{pairs.left,pairs.right,selection->left_rows,
                                            selection->right_rows,rows};
                launched(ov::intersection_areas(operands,result->overlap,workspace,outcome,
                                                &read),
                         "region pair overlap area launch failed");
            };
            const bool uniform_srid=!pairs.left.row_srid && !pairs.right.row_srid;
            if (!areas_only && uniform_srid && pairs.left_srid==pairs.right_srid)
                overlap(count);
            else {
                read.fetch();
                // Per-value labels can admit an overlay before the first
                // scan fault; later pairs must not mask it with engine work.
                if (!areas_only && !uniform_srid) {
                    const auto first=read[kFault];
                    const auto rows=first==pa::kNoFault ? count : pa::fault_position(first);
                    if (rows) overlap(rows);
                }
            }
            fault=read[kFault];
            // A row id outside its geometry stops the overlap at its plan
            // (the scan's fault names it): the pairs before it are overlaid
            // again, so that a lower failing overlap is the one reported.
            if (outcome.refusal!=UINT64_MAX) {
                require(fault!=pa::kNoFault && pa::fault_kind(fault)!=pa::kCrsMismatch &&
                            outcome.refusal>>4==pa::fault_position(fault),
                        CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"region pair overlap area refused a validated pair");
                outcome=ov::AreaOutcome{};
                if (pa::fault_position(fault)) overlap(pa::fault_position(fault));
            }
            drain.retire();
        }
        stats->kernel_launches = add(stats->kernel_launches, add(launches, workspace.launches));
        stats->primitive_calls=add(stats->primitive_calls,workspace.primitive_calls);
        // The lowest failing pair position over the scan's faults, the
        // overlap's failures and a pair over the engine's index width (the
        // overlap runs no pair after that one), a scan fault first at a tie.
        const uint64_t fault_at=fault==pa::kNoFault ? UINT64_MAX : pa::fault_position(fault);
        const uint64_t exceeding_at=outcome.exceeds_points ? outcome.exceeding_row : UINT64_MAX;
        if (outcome.failed_row<fault_at && outcome.failed_row<exceeding_at)
            overlay_failure(outcome.failed_row,outcome.failure);
        if (fault!=pa::kNoFault && fault_at<=exceeding_at) {
            const uint64_t position=fault_at;
            switch (pa::fault_kind(fault)) {
            case pa::kInvalidLeft:
                invalid_row("left",position,selected_row(c,selection->left_rows,position,stats));
            case pa::kInvalidRight:
                invalid_row("right",position,
                            selected_row(c,selection->right_rows,position,stats));
            default:
                crs_mismatch(position,
                    observed_label(c,left->zones.row_srid,left->zones.identity.srid,selected_row(c,selection->left_rows,position,stats),stats),
                    observed_label(c,right->zones.row_srid,right->zones.identity.srid,selected_row(c,selection->right_rows,position,stats),stats));
            }
        }
        // One pair over the engine's segment index alone (a batch over it
        // runs a range of pairs at a time inside the engine).
        if (outcome.exceeds_points) {
            char message[224]{};
            std::snprintf(message,sizeof(message),
                "the exact region intersection area pair at position %llu has curves that "
                "exceed the union engine's 2^31-point segment index",
                static_cast<unsigned long long>(exceeding_at));
            throw Failure(CUGEO_GEOMETRY_CUDA_CAPACITY,message);
        }

        result->length=count;
        stats->output_count=count;stats->retained_bytes=result->buffer->bytes;
        stats->scratch_bytes=workspace.scratch_peak();
        stats->context_owned_device_bytes=c->owned;
        stats->observed_peak=c->observed_residency();
        *out=result.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
