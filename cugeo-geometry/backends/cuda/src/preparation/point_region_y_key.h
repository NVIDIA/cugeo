// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace cugeo_geometry_cuda::preparation::point_region_y {

#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_HD
#endif

struct MembershipKeyLayout {
    uint32_t edge_bits=0;
    uint32_t segment_bits=0;
    uint32_t total_bits=0;
    uint32_t valid=0;
    uint64_t edge_mask=0;
    uint64_t vertices=0;
    uint64_t segments=0;
};

constexpr uint32_t domain_bits(uint64_t extent) noexcept {
    if (!extent) return 0;
    auto maximum=extent-1;
    uint32_t bits=0;
    while (maximum) {
        ++bits;
        maximum>>=1;
    }
    return bits;
}

constexpr MembershipKeyLayout membership_key_layout(
    uint64_t vertices,uint64_t segments) noexcept {
    if (!vertices || !segments) return {};
    const auto edge_bits=domain_bits(vertices);
    const auto segment_bits=domain_bits(segments);
    if (segment_bits>64-edge_bits)
        return {edge_bits,segment_bits,0,0,0,vertices,segments};
    const auto edge_mask=edge_bits==64 ? UINT64_MAX
        : edge_bits ? (UINT64_C(1)<<edge_bits)-1 : 0;
    return {edge_bits,segment_bits,edge_bits+segment_bits,1,edge_mask,
            vertices,segments};
}

CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_HD constexpr uint64_t compose_membership_key(
    uint32_t edge_bits,uint64_t segment,uint64_t edge) noexcept {
    return edge_bits==64 ? edge : (segment<<edge_bits)|edge;
}

constexpr bool membership_key(
    MembershipKeyLayout layout,uint64_t segment,uint64_t edge,
    uint64_t* result) noexcept {
    if (!result || !layout.valid || edge>=layout.vertices ||
        segment>=layout.segments || edge>layout.edge_mask) return false;
    if (layout.segment_bits<64 &&
        segment>=(UINT64_C(1)<<layout.segment_bits)) return false;
    if (layout.segment_bits==0 && segment) return false;
    // A 64-bit edge domain leaves no segment bits, so this branch also avoids
    // an undefined shift by 64.
    *result=compose_membership_key(layout.edge_bits,segment,edge);
    return true;
}

constexpr uint64_t membership_key_edge(
    MembershipKeyLayout layout,uint64_t key) noexcept {
    return key&layout.edge_mask;
}

constexpr uint64_t membership_key_segment(
    MembershipKeyLayout layout,uint64_t key) noexcept {
    return layout.edge_bits==64 ? 0 : key>>layout.edge_bits;
}

#undef CUGEO_GEOMETRY_CUDA_POINT_REGION_Y_HD

}
