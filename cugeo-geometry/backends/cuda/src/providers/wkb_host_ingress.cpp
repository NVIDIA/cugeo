// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host-resident WKB ingress: stage the caller's host column in provider-owned
// device memory and run the device WKB decoder over it. The staging is one
// accounted allocation that lives only for the call; the decoder copies into
// its own geometry storage, so nothing staged outlives the return.
#include "cuda_cpp_internal.hpp"
#include <cuda.h>

namespace cugeo_geometry_cuda::cuda_cpp {

cugeo_geometry_cuda_status geometry_decode_wkb_host(void* context,const cugeo_geometry_cuda_wkb_host_column_desc* input,void** out,
                                      cugeo_geometry_cuda_stats* stats,cugeo_geometry_cuda_diagnostic* d) noexcept {
    cugeo_geometry_cuda_status decoded=CUGEO_GEOMETRY_CUDA_SUCCESS;
    const auto staged=guarded(d,[&] {
        auto* c=static_cast<Context*>(context); Scope scope(c);
        const auto rows=input->rows;
        const bool bitmap=input->validity_encoding==CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
        stats->runtime_baseline=driver_memory().residency();
        AllocationPlan allocation(c,stats);
        // [offsets | payload | validity | row status | row SRID], each slot
        // 256-byte aligned, so the decoder's width alignment holds.
        Layout layout;
        const auto offsets_offset=layout.slot(input->offsets_bytes);
        const auto payload_offset=layout.slot(input->payload_bytes);
        const auto validity_offset=bitmap ? layout.slot(input->validity_bytes) : 0;
        const auto status_offset=input->row_status ? layout.slot(rows) : 0;
        const auto srid_offset=input->row_srid ? layout.slot(mul(rows,4)) : 0;
        Buffer staging(c,layout.bytes);
        Drain drain{c}; // Retire every staged read before the Buffer is released.
        upload(c,at<uint8_t>(staging,offsets_offset),input->offsets,input->offsets_bytes);
        upload(c,at<uint8_t>(staging,payload_offset),input->payload,input->payload_bytes);
        if (bitmap) upload(c,at<uint8_t>(staging,validity_offset),input->validity,input->validity_bytes);

        cugeo_geometry_cuda_cuda_wkb_decode_report report=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
        cugeo_geometry_cuda_cuda_wkb_column_desc wkb=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
        wkb.kind=input->kind; wkb.flags=input->flags; wkb.rows=rows;
        wkb.payload_bytes=input->payload_bytes;
        wkb.payload=input->payload_bytes ? at<uint8_t>(staging,payload_offset) : nullptr;
        wkb.offsets=at<int32_t>(staging,offsets_offset); wkb.offsets_bytes=input->offsets_bytes;
        wkb.validity_encoding=input->validity_encoding;
        if (bitmap) {
            wkb.validity=input->validity_bytes ? at<uint8_t>(staging,validity_offset) : nullptr;
            wkb.validity_bytes=input->validity_bytes; wkb.validity_bit_offset=input->validity_bit_offset;
        }
        if (input->row_status) { wkb.row_status=at<uint8_t>(staging,status_offset); wkb.row_status_bytes=rows; }
        if (input->row_srid) { wkb.row_srid=at<int32_t>(staging,srid_offset); wkb.row_srid_bytes=mul(rows,4); }
        wkb.identity=input->identity; wkb.report=&report;
        // The staging copies are ordered on the SDK stream, which is therefore
        // the decode's producer stream.
        wkb.cuda_context=c->context; wkb.producer_stream=static_cast<CUstream>(c->stream);
        wkb.device_ordinal=c->options.device_ordinal;
        decoded=geometry_decode_wkb(c,&wkb,out,stats,d);
        if (input->report) {
            const auto size=input->report->struct_size;
            *input->report=report; input->report->struct_size=size;
        }
        if (report.row_statuses_final) {
            if (input->row_status) download(c,input->row_status,wkb.row_status,rows);
            if (input->row_srid) download(c,input->row_srid,wkb.row_srid,mul(rows,4));
            synchronize(c);
        }
    });
    // A staging failure owns the diagnostic; otherwise the decoder's does.
    return staged ? staged : decoded;
}

}
