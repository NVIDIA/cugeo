// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/geometry/cuda/device_arena.hpp"

namespace cugeo_geometry_cuda::preparation {
// Copies the X and Y slots of count four-slot coordinates into two-slot
// destination; defined in xy_projection_kernel.cuh.
__global__ void project_xy_bits(const uint64_t* source,uint64_t* destination,uint64_t count);

// Device input is already readable on the caller's stream. Project directly
// into disjoint owned output; no staging allocation or coordinate memcpy.
template<class Checkpoint,class Launched>
void project_device_xy(double* destination,const double* source,uint64_t vertices,
                       cudaStream_t stream,Checkpoint checkpoint,Launched launched) {
    (void)sx::mul(vertices,32); (void)sx::mul(vertices,16);
    if (!vertices) return;
    if (!source || !destination) throw sx::Failure(2,"missing device projection span");
    checkpoint();
    const auto blocks=static_cast<unsigned>(std::min<uint64_t>(256,(vertices+127)/128));
    project_xy_bits<<<blocks,128,0,stream>>>(reinterpret_cast<const uint64_t*>(source),
        reinterpret_cast<uint64_t*>(destination),vertices);
    launched();
}

// Source remains four slots; retain only the exact XY payload bits. The caller
// owns a Drain declared after all owners. Upload, projection and later scratch
// users must all use this stream, including every error/cancellation exit.
template<class Upload,class Checkpoint,class Launched>
void project_host_xy(double* destination,const double* source,uint64_t vertices,
                     void* scratch,uint64_t scratch_bytes,cudaStream_t stream,
                     Upload upload,Checkpoint checkpoint,Launched launched,
                     uint64_t chunk_limit=UINT64_C(8)<<20) {
    (void)sx::mul(vertices,32); (void)sx::mul(vertices,16);
    if (!vertices) return;
    const auto bytes=std::min(chunk_limit,scratch_bytes)/32*32;
    if (!source || !destination || !scratch || bytes<32) throw sx::Failure(2,"projection staging span too small");
    for (uint64_t offset=0;offset<vertices;) {
        checkpoint(); const auto count=std::min(vertices-offset,bytes/32);
        upload(static_cast<double*>(scratch),source+offset*4,count*4);
        checkpoint();
        const auto blocks=static_cast<unsigned>(std::min<uint64_t>(256,(count+127)/128));
        project_xy_bits<<<blocks,128,0,stream>>>(static_cast<const uint64_t*>(scratch),
            reinterpret_cast<uint64_t*>(destination+offset*2),count);
        launched(); offset+=count;
    }
}
}
