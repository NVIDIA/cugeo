// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/fragments/radius.h"
#include "../../src/fragments/pair_domain.h"
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
void expect(bool value) { if (!value) throw std::runtime_error("proximity descriptor contract failed"); }
int main() {
    const char* message=nullptr; cugeo_geometry_cuda_radius_desc radius=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_radius_desc);
    radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR; radius.count=1; radius.scalar_validity=1;
    for (double value:std::array<double,6>{-INFINITY,-1.,-0.,0.,INFINITY,NAN}) {
        radius.scalar_value=value; expect(cugeo_geometry_cuda_cpp_radius_validate(&radius,0,&message)==0);
    }
    radius.scalar_validity=0; expect(cugeo_geometry_cuda_cpp_radius_validate(&radius,100,&message)==0);
    radius.count=0; expect(cugeo_geometry_cuda_cpp_radius_validate(&radius,0,&message)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    radius.count=1; radius.scalar_validity=2; expect(cugeo_geometry_cuda_cpp_radius_validate(&radius,0,&message)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    uint8_t validity[]={0,1}; radius=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_radius_desc); radius.mode=CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR; radius.count=2;
    // The value address is deliberately unreadable. Descriptor validation must
    // check its alignment/extent and validity, without reading radius payloads.
    radius.host_values=reinterpret_cast<const double*>(8); radius.host_values_bytes=16;
    radius.host_validity=validity; radius.host_validity_bytes=2; expect(cugeo_geometry_cuda_cpp_radius_validate(&radius,2,&message)==0);
    validity[0]=2; expect(cugeo_geometry_cuda_cpp_radius_validate(&radius,2,&message)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR); validity[0]=0;
    radius.scalar_value=-0.; expect(cugeo_geometry_cuda_cpp_radius_validate(&radius,2,&message)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR); radius.scalar_value=0.;
    radius.count=UINT64_MAX; expect(cugeo_geometry_cuda_cpp_radius_validate(&radius,UINT64_MAX,&message)==CUGEO_GEOMETRY_CUDA_CAPACITY);
    cugeo_geometry_cuda_pair_span span{CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT,0,nullptr,nullptr,0,0};
    expect(cugeo_geometry_cuda_cpp_pair_span_validate(1,0,&span,&message)==0);
    expect(cugeo_geometry_cuda_cpp_pair_span_validate(2,0,&span,&message)==CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR);
    span.mode=CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT; expect(cugeo_geometry_cuda_cpp_pair_span_validate(0,1,&span,&message)==0);
    span.mode=CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED; expect(cugeo_geometry_cuda_cpp_pair_span_validate(0,0,&span,&message)==0);
    span.mode=CUGEO_GEOMETRY_CUDA_PAIR_INDEXED; span.pair_count=UINT64_MAX;
    expect(cugeo_geometry_cuda_cpp_pair_span_validate(0,0,&span,&message)==CUGEO_GEOMETRY_CUDA_CAPACITY);
    std::cout<<"radius payload-independent host descriptors and zero-domain pairing shapes pass\n";
}
