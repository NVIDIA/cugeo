// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../geometry/point_region_y_directory.cuh"
#include "../geometry/region_view.cuh"
#include "point_region_y_key.h"
#include "point_region_y_policy.h"
#include <cub/device/device_segmented_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace cugeo_geometry_cuda::preparation::point_region_y {

__device__ __forceinline__ uint64_t owner_from_offsets(
    uint64_t child,uint64_t owners,const uint64_t* offsets) {
    uint64_t first=0,last=owners;
    while (first<last) {
        const auto middle=first+(last-first)/2;
        if (offsets[middle+1]<=child) first=middle+1;
        else last=middle;
    }
    return first<owners ? first : UINT64_MAX;
}

// Exact binary64 Y extent of one part.
struct YRange { double minimum,maximum; };
struct MergeYRange {
    __device__ YRange operator()(YRange a,YRange b) const {
        return {fmin(a.minimum,b.minimum),fmax(a.maximum,b.maximum)};
    }
};
struct VertexY {
    geometry::RegionView regions;
    __device__ YRange operator()(uint64_t vertex) const {
        const auto y=geometry::xy(regions,vertex,1);
        return {y,y};
    }
};
struct PartVertexBegin {
    geometry::RegionView regions;
    __device__ uint64_t operator()(uint64_t part) const {
        return regions.ring_coordinates[regions.part_rings[part]];
    }
};
struct PartVertexEnd {
    geometry::RegionView regions;
    __device__ uint64_t operator()(uint64_t part) const {
        return regions.ring_coordinates[regions.part_rings[part+1]];
    }
};

// One CUB segmented reduction over each part's contiguous vertices. With
// scratch==nullptr it only reports the scratch requirement.
inline cudaError_t part_y_ranges(void* scratch,size_t& scratch_bytes,
                                 const geometry::RegionView& regions,
                                 YRange* ranges,cudaStream_t stream) {
    const thrust::counting_iterator<uint64_t> index(0);
    return cub::DeviceSegmentedReduce::Reduce(
        scratch,scratch_bytes,
        thrust::make_transform_iterator(index,VertexY{regions}),ranges,
        static_cast<cuda::std::int64_t>(regions.parts),
        thrust::make_transform_iterator(index,PartVertexBegin{regions}),
        thrust::make_transform_iterator(index,PartVertexEnd{regions}),
        MergeYRange{},YRange{DBL_MAX,-DBL_MAX},stream);
}

// Directory totals, cleared before assign_part_bins.
enum DirectoryTotal : unsigned { total_slots=0,total_memberships=1,total_maximum_bins=2,total_indexed_parts=3,total_count=4 };

// Publishes each part's exact Y extent and its bin count for one density
// tier. bins64 is the scan input for part slot bases. Saturated float
// envelopes and non-finite or dimensionless spans keep fixed ranges.
__global__ void assign_part_bins(
    geometry::RegionView regions,const YRange* ranges,uint32_t edges_per_bin,
    double* ymin,double* ymax,uint32_t* bins,uint64_t* bins64,uint64_t* totals,
    uint64_t minimum_edges) {
    const auto lane=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const auto stride=uint64_t(gridDim.x)*blockDim.x;
    for (uint64_t part=lane;part<regions.parts;part+=stride) {
        const auto first=regions.part_rings[part];
        const auto last=regions.part_rings[part+1];
        const auto vertices=regions.ring_coordinates[last]-regions.ring_coordinates[first];
        // Each ring of n coordinates owns n-1 directed edges.
        const auto edges=vertices-(last-first);
        const auto minimum=ranges[part].minimum,maximum=ranges[part].maximum;
        const auto span=maximum-minimum;
        const bool safe=first!=last && isfinite(minimum) && isfinite(maximum) &&
            minimum>=-double(FLT_MAX) && maximum<=double(FLT_MAX) &&
            span>0 && isfinite(span);
        const auto selected=safe ? point_region_y::part_bins(edges,edges_per_bin,minimum_edges) : 0u;
        ymin[part]=minimum; ymax[part]=maximum;
        bins[part]=selected; bins64[part]=selected;
        if (selected) {
            atomicMax(reinterpret_cast<unsigned long long*>(totals+total_maximum_bins),
                      static_cast<unsigned long long>(selected));
            atomicAdd(reinterpret_cast<unsigned long long*>(totals+total_indexed_parts),1ull);
        }
    }
}

// Membership bin range of one directed edge of an indexed part. Returns false
// for a raw row's repeated directed vertex; an image keeps that boundary.
__device__ __forceinline__ bool edge_bins(
    geometry::RegionView regions,uint64_t edge,double minimum,double maximum,
    uint32_t bins,uint64_t* first_bin,uint64_t* last_bin) {
    const auto ax=geometry::xy(regions,edge,0);
    const auto ay=geometry::xy(regions,edge,1);
    const auto bx=geometry::xy(regions,edge+1,0);
    const auto by=geometry::xy(regions,edge+1,1);
    if (ax==bx && ay==by) {
        if (!regions.source_families) return false;
        const auto ring=owner_from_offsets(edge,regions.rings,regions.ring_coordinates);
        const auto part=owner_from_offsets(ring,regions.parts,regions.part_rings);
        const auto row=owner_from_offsets(part,regions.storage_rows(),regions.row_parts);
        if (row==UINT64_MAX || !cugeo_geometry_cuda::geometry::intersects_image(regions,row)) return false;
    }
    // Outward fp32 ends and the monotone shared bin function make this range
    // contain the bin of every admissible point envelope (see
    // geometry::point_region_y_bin). No adjacent-bin padding is needed.
    const auto first=geometry::point_region_y_bin(
        double(geometry::profile_down(fmin(ay,by))),minimum,maximum,bins);
    const auto last=geometry::point_region_y_bin(
        double(geometry::profile_up(fmax(ay,by))),minimum,maximum,bins);
    if (first<0 || last<0) return false;
    *first_bin=static_cast<uint64_t>(first);
    *last_bin=static_cast<uint64_t>(last);
    return true;
}

// Visits every membership (slot base, first bin, last bin, edge) of every
// indexed part. Each warp owns fixed 1,024-vertex chunks of the global
// coordinate array, so one dense ring cannot serialize on one warp. Lanes
// stride the chunk for coalesced loads; one binary search places the chunk
// and each lane then advances its ring/part owner monotonically.
constexpr uint64_t membership_chunk=1024;
inline unsigned membership_blocks(uint64_t vertices) {
    const auto warps=(vertices+membership_chunk-1)/membership_chunk;
    return static_cast<unsigned>(std::max<uint64_t>(1,std::min<uint64_t>(65535,(warps*32+127)/128)));
}
template<class Visit>
__device__ __forceinline__ void for_each_membership(
    const geometry::RegionView& regions,const double* part_ymin,const double* part_ymax,
    const uint32_t* part_bins,const uint64_t* part_slots,Visit visit) {
    const auto lane=uint64_t(threadIdx.x&31);
    const auto warp=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)>>5;
    const auto warps=(uint64_t(gridDim.x)*blockDim.x)>>5;
    for (uint64_t chunk=warp;chunk*membership_chunk<regions.vertices;chunk+=warps) {
        const auto chunk_begin=chunk*membership_chunk;
        const auto chunk_end=min(chunk_begin+membership_chunk,regions.vertices);
        auto ring=owner_from_offsets(chunk_begin,regions.rings,regions.ring_coordinates);
        if (ring==UINT64_MAX) continue;
        auto part=owner_from_offsets(ring,regions.parts,regions.part_rings);
        if (part==UINT64_MAX) continue;
        for (auto edge=chunk_begin+lane;edge<chunk_end;edge+=32) {
            while (ring<regions.rings && regions.ring_coordinates[ring+1]<=edge) ++ring;
            if (ring>=regions.rings) break;
            while (part<regions.parts && regions.part_rings[part+1]<=ring) ++part;
            if (part>=regions.parts) break;
            // The last coordinate of a ring starts no directed edge.
            if (edge+1>=regions.ring_coordinates[ring+1]) continue;
            const auto bins=part_bins[part];
            if (!bins) continue;
            uint64_t first=0,last=0;
            if (!edge_bins(regions,edge,part_ymin[part],part_ymax[part],bins,&first,&last)) continue;
            visit(part_slots[part],first,last,edge);
        }
    }
}

__global__ void count_memberships(
    geometry::RegionView regions,const double* part_ymin,const double* part_ymax,
    const uint32_t* part_bins,const uint64_t* part_slots,uint64_t* counts) {
    for_each_membership(regions,part_ymin,part_ymax,part_bins,part_slots,
        [&](uint64_t base,uint64_t first,uint64_t last,uint64_t) {
            for (auto bin=first;bin<=last;++bin)
                atomicAdd(reinterpret_cast<unsigned long long*>(counts+base+bin),1ull);
        });
}

__global__ void directory_totals(
    const uint32_t* part_bins,const uint64_t* part_slots,uint64_t parts,
    const uint64_t* counts,const uint64_t* offsets,uint64_t* totals) {
    if (!blockIdx.x && !threadIdx.x) {
        const auto slots=parts ? part_slots[parts-1]+part_bins[parts-1] : 0;
        totals[total_slots]=slots;
        totals[total_memberships]=slots ? offsets[slots-1]+counts[slots-1] : 0;
    }
}

__global__ void scatter_memberships(
    geometry::RegionView regions,const double* part_ymin,const double* part_ymax,
    const uint32_t* part_bins,const uint64_t* part_slots,const uint64_t* offsets,
    uint64_t* cursors,uint32_t edge_bits,uint64_t* membership_keys) {
    for_each_membership(regions,part_ymin,part_ymax,part_bins,part_slots,
        [&](uint64_t base,uint64_t first,uint64_t last,uint64_t edge) {
            for (auto bin=first;bin<=last;++bin) {
                const auto segment=base+bin;
                const auto position=offsets[segment]+atomicAdd(
                    reinterpret_cast<unsigned long long*>(cursors+segment),1ull);
                membership_keys[position]=compose_membership_key(
                    edge_bits,segment,edge);
            }
        });
}

__global__ void decode_membership_keys(
    const uint64_t* keys,uint64_t memberships,uint64_t edge_mask,
    uint64_t* entries) {
    const auto lane=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const auto stride=uint64_t(gridDim.x)*blockDim.x;
    for (auto position=lane;position<memberships;position+=stride)
        entries[position]=keys[position]&edge_mask;
}

}
