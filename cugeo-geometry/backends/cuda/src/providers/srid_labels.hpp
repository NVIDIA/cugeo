// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuda_cpp_internal.hpp"
#include "../device/srid_labels.h"

#include <algorithm>
#include <array>
#include <optional>

namespace cugeo_geometry_cuda::cuda_cpp {

template <class T>
inline T observed_value(Context* c,const T* values,uint64_t row,cugeo_geometry_cuda_stats* stats,
                        geometry::OperandRows rows={}) {
    T value{};
    if (rows.keys) {
        Buffer storage(c,sizeof(value));Drain drain{c};
        launched(cugeo_geometry_cuda_cpp_wkb_operand_value(reinterpret_cast<const uint8_t*>(values),rows.keys,
            rows.count,add(row,rows.first),at<uint8_t>(storage,0),c->stream,
            &stats->kernel_launches,sizeof(value)),"operand metadata lookup failed");
        download(c,&value,storage.address,sizeof(value));drain.retire();
    } else { download(c,&value,values+row,sizeof(value));synchronize(c); }
    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(value));++stats->scalar_reads;
    return value;
}

inline int32_t observed_label(Context* c,const int32_t* labels,int32_t uniform,uint64_t row,
                               cugeo_geometry_cuda_stats* stats,geometry::OperandRows rows={}) {
    return labels ? observed_value(c,labels,row,stats,rows) : uniform;
}

// Copies the logical prefix or the rows named by a validated selection.
// The caller has initialized output states (NULL for unused or invalid IDs),
// holds a Drain declared after output and retires it before either storage dies.
inline void enqueue_labels(Context* c,const Geometry& input,Geometry& output,cugeo_geometry_cuda_stats* stats,
                            const uint64_t* rows=nullptr) {
    require(input.identity.srid_mode==output.identity.srid_mode,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"geometry label mode differs");
    if (input.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) return;
    require(rows || output.rows<=input.rows,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"geometry label prefix exceeds input");
    const auto bytes=mul(output.rows,4);
    const auto* labels=input.row_labels();
    output.label_storage=std::make_unique<Buffer>(c,bytes);
    auto* destination=bytes ? at<int32_t>(*output.label_storage,0) : nullptr;
    if (bytes && rows) {
        const auto* states=output.wkb ? output.wkb->view.states
            : output.kind==CUGEO_GEOMETRY_CUDA_POINT ? output.points.states : output.zones.states;
        launched(cugeo_geometry_cuda_cpp_srid_gather(labels,rows,states,output.rows,destination,0,c->stream),
                 "geometry label gather failed");
        ++stats->kernel_launches;
    } else if (bytes) {
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(destination),
            reinterpret_cast<CUdeviceptr>(labels),bytes,static_cast<CUstream>(c->stream)));
        stats->d2d_bytes=add(stats->d2d_bytes,bytes);
    }
    if (output.wkb) output.wkb->view.row_srid=destination;
    else if (output.kind==CUGEO_GEOMETRY_CUDA_POINT) output.points.row_srid=destination;
    else output.zones.row_srid=destination;
}

// Immutable validated domains are ready on c->stream. One download returns
// every domain's present-label bounds, with each row in its original domain.
template <std::size_t N>
inline std::array<cugeo_geometry_cuda_srid_bounds,N> label_bounds(Context* c,
    const std::array<cugeo_geometry_cuda_srid_domain,N>& domains,cugeo_geometry_cuda_stats* stats) {
    static_assert(N>0);
    AllocationPlan plan(c,stats);
    std::array<uint64_t,N> bytes{};
    uint64_t maximum=0;
    for (const auto& domain:domains)
        require(domain.count<=INT64_MAX,CUGEO_GEOMETRY_CUDA_CAPACITY,
                "SRID label domain exceeds the reduction extent");
    for (std::size_t i=0;i<N;++i) {
        launched(cugeo_geometry_cuda_cpp_srid_bounds(domains[i],nullptr,&bytes[i],nullptr,c->stream),
                 "SRID label scratch query failed");
        maximum=std::max(maximum,bytes[i]);
    }
    Layout layout;
    const auto result_at=layout.slot(N*sizeof(cugeo_geometry_cuda_srid_bounds));
    const auto scratch_at=layout.slot(maximum);
    Buffer storage(c,layout.bytes);
    auto* result=at<cugeo_geometry_cuda_srid_bounds>(storage,result_at);
    Drain drain{c};
    for (std::size_t i=0;i<N;++i)
        launched(cugeo_geometry_cuda_cpp_srid_bounds(domains[i],at<uint8_t>(storage,scratch_at),&bytes[i],result+i,c->stream),
                 "SRID label reduction failed");
    std::array<cugeo_geometry_cuda_srid_bounds,N> host{};
    download(c,host.data(),result,sizeof(host));
    drain.retire();
    stats->primitive_calls=add(stats->primitive_calls,N);
    stats->d2h_bytes=add(stats->d2h_bytes,sizeof(host));
    ++stats->scalar_reads;
    stats->scratch_bytes=std::max(stats->scratch_bytes,storage.bytes);
    return host;
}

struct LabelMismatch { int32_t left, right; uint64_t left_row, right_row; };

inline std::optional<LabelMismatch> label_mismatch(const std::array<cugeo_geometry_cuda_srid_bounds,2>& bounds) {
    const auto& l=bounds[0];const auto& r=bounds[1];
    if (l.min_row==UINT64_MAX || r.min_row==UINT64_MAX) return std::nullopt;
    if (l.min_key==l.max_key && r.min_key==r.max_key && l.min_key==r.min_key) return std::nullopt;
    if (l.min_key!=r.max_key)
        return LabelMismatch{int32_t(l.min_key^0x80000000u),int32_t(r.max_key^0x80000000u),l.min_row,r.max_row};
    return LabelMismatch{int32_t(l.max_key^0x80000000u),int32_t(r.min_key^0x80000000u),l.max_row,r.min_row};
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
