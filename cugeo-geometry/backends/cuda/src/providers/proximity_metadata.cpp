// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <climits>
#include <algorithm>
#include "fragment_internal.hpp"
#include "../fragments/proximity_metadata.h"
namespace cugeo_geometry_cuda::cuda_cpp {
void build_proximity_flags(Context* c,Index* index,void* cancel,cugeo_geometry_cuda_stats* stats,
    const Buffer* primary_scratch,const Buffer* secondary_scratch,
    const Buffer* tertiary_scratch,uint64_t* logical_workspace_peak) {
    // API calls, jobs, index inspection and index destruction serialize through
    // the owning context. Only complete metadata is published to this index.
    if(index->rows<=1 || index->proximity_metadata_scanned)return;
    cugeo_geometry_cuda_prepared_view view{};view.struct_size=sizeof(view);view.abi_version=1;
    require(!cugeo_geometry_cuda_cpp_get_prepared_view(index->session,&view),CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"prepared metadata view unavailable");
    const auto flag_payload=mul(view.tree_leaves,2);
    // One CUB segmented reduction computes every leaf flag; the bounded
    // per-row scan (work_per_launch vertices per launch, one launch per
    // chunk of the largest row) remains for leaf counts above INT_MAX.
    const bool single_pass=view.tree_leaves<=uint64_t(INT_MAX);
    size_t reduce_bytes=0;
    if(single_pass)launched(cugeo_geometry_cuda_cpp_proximity_metadata_reduce(&view,nullptr,nullptr,&reduce_bytes,nullptr,c->stream),
             "proximity metadata scratch query failed");
    Layout layout;const auto cursors_offset=layout.slot(std::max<uint64_t>(reduce_bytes,mul(view.tree_leaves,8))),control_offset=layout.slot(8);
    const auto physical=add(align(flag_payload,c->granularity),align(layout.bytes,c->granularity));
    std::unique_ptr<Buffer> flags,scratch;
    try {
        // Mandatory result/traversal allocations are already owned. Admission
        // includes both optional VMM mappings at their actual rounded sizes.
        if(physical>c->cap(physical))return;
        flags=std::make_unique<Buffer>(c,flag_payload);
        scratch=std::make_unique<Buffer>(c,layout.bytes);
    } catch(const Failure& failure) {
        // Only allocation-stage capacity is optional. Local buffers release
        // partial admission; device failures and all post-launch failures escape.
        if(failure.status==CUGEO_GEOMETRY_CUDA_CAPACITY)return;
        throw;
    }
    Drain drain{c};
    auto* flag_data=static_cast<uint8_t*>(flags->address);
    auto* cursors=at<uint64_t>(*scratch,cursors_offset);auto* control=at<int>(*scratch,control_offset);
    checkpoint(cancel);submitted(cugeo_geometry_cuda_cpp_proximity_metadata_start(view.tree_leaves,flag_data,cursors,control,c->stream));
    int host[2]={1,0};
    if(single_pass) {
        size_t bytes=reduce_bytes;
        checkpoint(cancel);submitted(cugeo_geometry_cuda_cpp_proximity_metadata_reduce(&view,flag_data,cursors,&bytes,control,c->stream));stats->kernel_launches+=2;
        download(c,host,control,8);synchronize(c);stats->d2h_bytes=add(stats->d2h_bytes,8);++stats->scalar_reads;
    }
    while(host[0]) {
        checkpoint(cancel);submitted(cugeo_geometry_cuda_cpp_proximity_metadata_step(&view,c->options.work_per_launch,flag_data,cursors,control,c->stream));++stats->kernel_launches;
        download(c,host,control,8);synchronize(c);stats->d2h_bytes=add(stats->d2h_bytes,8);++stats->scalar_reads;
    }
    if(host[1]) {
        for(auto base=view.tree_leaves/2;base;base/=2) {
            checkpoint(cancel);submitted(cugeo_geometry_cuda_cpp_proximity_metadata_parents(base,flag_data,c->stream));++stats->kernel_launches;
        }
        synchronize(c);checkpoint(cancel);
        if(logical_workspace_peak) {
            uint64_t logical=layout.bytes;
            if(primary_scratch)logical=add(logical,primary_scratch->logical_bytes);
            if(secondary_scratch)logical=add(logical,secondary_scratch->logical_bytes);
            if(tertiary_scratch)logical=add(logical,tertiary_scratch->logical_bytes);
            *logical_workspace_peak=std::max(*logical_workspace_peak,logical);
        }
        stats->scratch_bytes=std::max(stats->scratch_bytes,pin_bytes({primary_scratch,secondary_scratch,tertiary_scratch,scratch.get()}));
        index->proximity_flags=std::move(flags);
    } else {
        if(logical_workspace_peak) {
            uint64_t logical=add(flag_payload,layout.bytes);
            if(primary_scratch)logical=add(logical,primary_scratch->logical_bytes);
            if(secondary_scratch)logical=add(logical,secondary_scratch->logical_bytes);
            if(tertiary_scratch)logical=add(logical,tertiary_scratch->logical_bytes);
            *logical_workspace_peak=std::max(*logical_workspace_peak,logical);
        }
        checkpoint(cancel);stats->scratch_bytes=std::max(stats->scratch_bytes,pin_bytes({primary_scratch,secondary_scratch,tertiary_scratch,scratch.get(),flags.get()}));
    }
    index->proximity_metadata_scanned=true;
    stats->observed_peak=std::max<uint64_t>(stats->observed_peak,c->observed_residency());
}
}
