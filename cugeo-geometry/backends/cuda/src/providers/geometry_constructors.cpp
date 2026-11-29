// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"
#include "../device/geometry_constructors.h"
#include <climits>
#include <optional>

namespace cugeo_geometry_cuda::cuda_cpp {
cugeo_geometry_cuda_status geometry_construct_device(void* context,const cugeo_geometry_cuda_cuda_geometry_construct_desc* in,
    void** out,cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic,[&] {
        auto* c=static_cast<Context*>(context);Scope scope(c);
        require(in->cuda_context==c->context && in->device_ordinal==c->options.device_ordinal,
            CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"constructor context/device mismatch");
        stream_owner(c,in->producer_stream);assurance(in->identity);
        require(in->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "this descriptor supplies one uniform SRID and no per-value label span");
        require(in->identity.srid==0,CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"coordinate constructors require SRID 0");
        require(in->rows<uint64_t(INT_MAX)*32,CUGEO_GEOMETRY_CUDA_CAPACITY,"constructor row domain exceeded");
        mul(in->rows,93);
        const auto active=in->operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT ? 2 : 4;
        for (int i=0;i<active;++i) {
            const auto& col=in->ordinates[i];
            require(col.length==in->rows || col.length==1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"constructor column length differs");
            require(col.values_bytes==mul(col.length,8) &&
                ((!col.values_bytes && !col.values) || (col.values_bytes && col.values &&
                    reinterpret_cast<uintptr_t>(col.values)%8==0)),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"constructor ordinate span differs");
            uint64_t mask=0;
            if (col.validity_encoding==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8) mask=col.length;
            else if (col.validity_encoding==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP)
                mask=add(add(col.validity_bit_offset,col.length),7)/8;
            else require(col.validity_encoding==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"unknown constructor validity encoding");
            require((col.validity_encoding==CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP || !col.validity_bit_offset) &&
                col.validity_bytes==mask && (mask ? col.validity!=nullptr : col.validity==nullptr),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"constructor validity span differs");
            device_span(c,col.values,col.values_bytes);device_span(c,col.validity,col.validity_bytes);
        }
        require(in->selected_bytes==(in->selected ? in->rows : 0) && (in->rows || !in->selected),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"constructor demand span differs");
        device_span(c,in->selected,in->selected_bytes);
        Event ready;driver(cuEventRecord(ready.value,in->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
        stats->runtime_baseline=c->residency();AllocationPlan plan(c,stats);
        const bool point=in->operation==CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT;
        const uint64_t record=point ? 21 : 93;
        cugeo_geometry_cuda_cpp_constructor_facts facts{};
        // Live through the storage allocation, which can then share its page.
        auto packet=std::make_unique<Buffer>(c,sizeof(facts));
        {
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_constructor_count(*in,at<cugeo_geometry_cuda_cpp_constructor_facts>(*packet,0),c->stream),
                "constructor facts failed");++stats->kernel_launches;
            download(c,&facts,packet->address,sizeof(facts));
            drain.retire();
            stats->scratch_bytes=packet->bytes;
        }
        stats->d2h_bytes=sizeof(facts);stats->scalar_reads=1;
        require(!facts.invalid,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"constructor validity/demand byte is not Boolean");
        // Fixed slots need no presence scan but keep a zero slot per NULL row.
        // They stay while those NULL slots take no more bytes than the offsets
        // column every layout holds, so the output is at most twice the packed
        // one; past that, records pack behind a presence scan.
        const auto offsets_bytes=mul(add(in->rows,1),8);
        const bool packed=mul(in->rows-facts.present,record)>offsets_bytes;
        Layout layout;
        const auto offsets=layout.slot(offsets_bytes),payload=layout.slot(mul(packed ? facts.present : in->rows,record));
        const auto states=layout.slot(in->rows),dims=layout.slot(in->rows),families=layout.slot(in->rows);
        const auto claims=layout.slot(mul(facts.nan_points,8));
        auto storage=std::make_unique<Buffer>(c,layout.bytes);
        cugeo_geometry_cuda_cpp_wkb_view view{};view.rows=in->rows;
        view.offsets=at<int64_t>(*storage,offsets);view.offsets_bytes=offsets_bytes;
        view.payload_bytes=mul(packed ? facts.present : in->rows,record);
        view.payload=view.payload_bytes ? at<uint8_t>(*storage,payload) : nullptr;
        view.states=in->rows ? at<uint8_t>(*storage,states) : nullptr;view.states_bytes=in->rows;
        view.dimensions=in->rows ? at<uint8_t>(*storage,dims) : nullptr;view.dimensions_bytes=in->rows;
        view.families=in->rows ? at<uint8_t>(*storage,families) : nullptr;view.families_bytes=in->rows;
        view.nan_points_bytes=mul(facts.nan_points,8);
        view.nan_points=view.nan_points_bytes ? at<uint64_t>(*storage,claims) : nullptr;
        uint64_t select_bytes=0,scan_bytes=0;
        if (facts.nan_points)
            launched(cugeo_geometry_cuda_cpp_constructor_claims(*in,record,nullptr,nullptr,nullptr,nullptr,&select_bytes,c->stream),
                "constructor claim sizing failed");
        if (packed)
            launched(cugeo_geometry_cuda_cpp_constructor_offsets(*in,record,nullptr,nullptr,&scan_bytes,c->stream),
                "constructor offset scan sizing failed");
        {
            std::optional<Buffer> work;
            if (facts.nan_points || packed) work.emplace(c,std::max(add(select_bytes,8),scan_bytes));
            Drain drain{c};
            if (packed) {
                launched(cugeo_geometry_cuda_cpp_constructor_offsets(*in,record,const_cast<int64_t*>(view.offsets),
                    at<uint8_t>(*work,0),&scan_bytes,c->stream),"constructor offset scan failed");
                ++stats->primitive_calls;
            }
            launched(cugeo_geometry_cuda_cpp_constructor_write(*in,view,record,packed,c->stream),"constructor write failed");
            ++stats->kernel_launches;
            if (facts.nan_points) {
                launched(cugeo_geometry_cuda_cpp_constructor_claims(*in,record,packed ? view.offsets : nullptr,
                    const_cast<uint64_t*>(view.nan_points),at<uint64_t>(*work,0),at<uint8_t>(*work,8),
                    &select_bytes,c->stream),"constructor claims failed");
                ++stats->primitive_calls;
            }
            if (work) stats->scratch_bytes=std::max(stats->scratch_bytes,work->bytes);
            drain.retire();
        }
        packet.reset();
        // The rows are this call's own records: their inventory is what it
        // wrote, so the geometry is adopted without a validation walk.
        const auto present=facts.present;
        cugeo_geometry_cuda_cpp_wkb_summary summary{};
        summary.parts=present;summary.rings=point ? 0 : present;summary.vertices=point ? present : 5*present;
        summary.payload_bytes=view.payload_bytes;summary.max_row_bytes=present ? record : 0;
        summary.fields=(point ? 2 : 4)*present;summary.max_fields=present ? (point ? 2 : 4) : 0;
        summary.root_facts=present ? (point ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON) : 0;
        summary.axes_mask=in->rows ? CUGEO_GEOMETRY_CUDA_AXES_MASK_XY : 0;
        summary.present_axes=present ? CUGEO_GEOMETRY_CUDA_AXES_MASK_XY : 0;
        auto geometry=std::make_unique<Geometry>(std::move(storage),view,summary,in->identity);
        stats->retained_bytes=geometry->buffer->bytes;stats->output_count=in->rows;
        stats->context_owned_device_bytes=c->owned;stats->observed_peak=c->observed_residency();
        *out=geometry.release();
    });
}
}
