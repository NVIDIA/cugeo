// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "recognition.cuh"
#include <chrono>
#include <optional>
#include <utility>
#include <nvtx3/nvToolsExt.h>

// Verbatim bitwise kernel from frozen projection-v2. Numerical predicates and
// public coordinate transport remain unchanged.
__global__ void project_xy_bits(const uint64_t* source,uint64_t* destination,uint64_t n) {
    for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x) {
        destination[2*i]=source[4*i];destination[2*i+1]=source[4*i+1];
    }
}
namespace cooperative {
enum class Mode { Raw, Sequential, Cooperative };
enum class Failure { None, AfterCopy, AfterProjection, AfterRecognition };
struct Result {
    codec::Stats metadata{};
    uint64_t coordinate_bytes=0,key_bytes=0,projection_launches=0,last_chunk_vertices=0;
    uint64_t slices=0,cooperative_slices=0,cooperative_scanned_bytes=0,remaining_scanned_bytes=0;
    double recognition_ms=0,complete_ms=0;
};
inline Result import(const double* coordinates,uint64_t vertices,uint64_t* xy,void* stage,uint64_t staging_bytes,
                     const std::array<codec::Span,6>& spans,const int64_t* keys,const uint8_t* validity,
                     int64_t* output_keys,uint8_t* output_validity,uint64_t rows,Mode mode,cudaStream_t stream,
                     Failure injected=Failure::None,uint64_t chunk_bytes=UINT64_C(8)<<20){
    using Clock=std::chrono::steady_clock;const auto start=Clock::now();Result result;
    codec::product(vertices,32);codec::product(vertices,16);codec::product(rows,9);
    codec::require(!vertices||(coordinates&&xy&&stage),"missing projection buffer");
    codec::require(!rows||(keys&&validity&&output_keys&&output_validity),"missing key transfer buffer");
    codec::require(!vertices||(reinterpret_cast<uintptr_t>(xy)%8==0&&reinterpret_cast<uintptr_t>(stage)%8==0),"unaligned projection destination/staging");
    codec::require(!rows||reinterpret_cast<uintptr_t>(output_keys)%8==0,"unaligned key destination");
    chunk_bytes=std::min(chunk_bytes,staging_bytes)/32*32;
    codec::require(!vertices||chunk_bytes>=32,"projection staging span too small");
    codec::address_end(coordinates,vertices*32);codec::address_end(keys,rows*8);codec::address_end(validity,rows);
    std::array<std::pair<const void*,uint64_t>,10> outputs{};
    outputs[0]={xy,vertices*16};outputs[1]={stage,vertices?chunk_bytes:0};
    outputs[2]={output_keys,rows*8};outputs[3]={output_validity,rows};
    for(unsigned i=0;i<6;++i)outputs[i+4]={spans[i].destination,codec::validate(spans[i])};
    for(unsigned i=0;i<outputs.size();++i){const auto end=codec::address_end(outputs[i].first,outputs[i].second);
        for(unsigned j=0;j<i;++j){if(!outputs[i].second||!outputs[j].second)continue;
            codec::require(end<=reinterpret_cast<uintptr_t>(outputs[j].first)||codec::address_end(outputs[j].first,outputs[j].second)<=reinterpret_cast<uintptr_t>(outputs[i].first),"import output/staging spans alias");}}
    // Raw shares all preflight checks but never inspects metadata contents.
    std::optional<State> state;
    if(mode!=Mode::Raw){const auto time=Clock::now();state.emplace(spans);result.recognition_ms+=std::chrono::duration<double,std::milli>(Clock::now()-time).count();}
    else for(unsigned i=0;i<6;++i){codec::require(static_cast<unsigned>(spans[i].field)==i,"metadata field ordering or identity differs");const auto bytes=codec::validate(spans[i]);
        for(unsigned j=0;j<i;++j){const auto prior=codec::validate(spans[j]);if(!bytes||!prior)continue;
            codec::require(codec::address_end(spans[i].destination,bytes)<=reinterpret_cast<uintptr_t>(spans[j].destination)||codec::address_end(spans[j].destination,prior)<=reinterpret_cast<uintptr_t>(spans[i].destination),"metadata output spans alias");}}
    struct Drain{cudaStream_t stream;bool active=true;~Drain(){if(active)cudaStreamSynchronize(stream);}} drain{stream};
    auto scan_slice=[&]{
        nvtxRangePushA("recognition_slice");
        struct Pop{~Pop(){nvtxRangePop();}} pop;
        const auto time=Clock::now();const auto consumed=state->advance();
        result.recognition_ms+=std::chrono::duration<double,std::milli>(Clock::now()-time).count();return consumed;
    };
    for(uint64_t offset=0;offset<vertices;){const auto n=std::min(vertices-offset,chunk_bytes/32);
        codec::check(cudaMemcpyAsync(stage,coordinates+4*offset,n*32,cudaMemcpyHostToDevice,stream));result.coordinate_bytes+=n*32;
        if(injected==Failure::AfterCopy)throw std::runtime_error("injected after coordinate copy");
        const auto blocks=static_cast<unsigned>(std::min<uint64_t>(256,(n+127)/128));
        project_xy_bits<<<blocks,128,0,stream>>>(static_cast<const uint64_t*>(stage),xy+2*offset,n);codec::check(cudaGetLastError());
        ++result.projection_launches;result.last_chunk_vertices=n;offset+=n;
        if(injected==Failure::AfterProjection)throw std::runtime_error("injected after projection enqueue");
        if(mode==Mode::Cooperative&&!state->done()){
            result.cooperative_scanned_bytes+=scan_slice();++result.cooperative_slices;}
    }
    if(state){while(!state->done())result.remaining_scanned_bytes+=scan_slice();
        result.metadata=state->stats;result.slices=state->slices;}
    if(injected==Failure::AfterRecognition)throw std::runtime_error("injected after complete recognition");
    uint64_t maximum=0;
    for(unsigned i=0;i<6;++i){const auto bytes=codec::product(spans[i].count,codec::width(spans[i].field));
        if(state&&state->parameters.items[i].encoded)maximum=std::max(maximum,spans[i].count);
        else if(bytes){codec::check(cudaMemcpyAsync(spans[i].destination,spans[i].source,bytes,cudaMemcpyHostToDevice,stream));result.metadata.explicit_h2d_bytes+=bytes;}}
    if(maximum){const auto blocks=static_cast<unsigned>(std::min<uint64_t>(256,(maximum-1)/128+1));
        codec::materialize<<<blocks,128,0,stream>>>(state->parameters);codec::check(cudaGetLastError());
        result.metadata.kernel_argument_bytes=sizeof(codec::Parameters);result.metadata.custom_launches=1;}
    if(rows){codec::check(cudaMemcpyAsync(output_keys,keys,rows*8,cudaMemcpyHostToDevice,stream));codec::check(cudaMemcpyAsync(output_validity,validity,rows,cudaMemcpyHostToDevice,stream));result.key_bytes=rows*9;}
    codec::check(cudaStreamSynchronize(stream));drain.active=false;
    result.complete_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();return result;
}
}
