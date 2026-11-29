// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_gather.h"
#include "../io/geometry_wkb_row.cuh"
#include "../io/wkb_walk.cuh"

#include "../geometry/region_layout.h"
#include "../fragments/kernel_residency.cuh"

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_memcpy.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/iterator>
#include <cuda_runtime.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <climits>
#include <cstddef>

namespace {

constexpr unsigned kBlock = cugeo_geometry_cuda_cpp_gather_block_threads;
using AxesReduce = cub::BlockReduce<uint32_t, kBlock>;

static_assert(CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT == uint64_t{INT_MAX} * 32,
              "struct-scan tile floor");

struct CountsSum {
    __host__ __device__ cugeo_geometry_cuda_cpp_gather_counts operator()(
        const cugeo_geometry_cuda_cpp_gather_counts& a,
        const cugeo_geometry_cuda_cpp_gather_counts& b) const {
        return {a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices};
    }
};

struct BitOr {
    __device__ uint32_t operator()(uint32_t a, uint32_t b) const { return a | b; }
};

__device__ uint32_t family_bit(uint8_t family) {
    return family == 1   ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT
           : family == 2 ? CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING
           : family == 3 ? CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
           : family == 4 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT
           : family == 5 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING
           : family == 6 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON
                         : 0u;
}

__device__ uint8_t region_point_state(const cugeo_geometry_cuda_rt_points& points, uint64_t row) {
    const auto state = points.states[row];
    return state == CUGEO_GEOMETRY_CUDA_NONEMPTY && isnan(points.coordinates[4 * row]) &&
                   isnan(points.coordinates[4 * row + 1])
               ? uint8_t{CUGEO_GEOMETRY_CUDA_EMPTY}
               : state;
}

// The source and row of output row i; false for a NULL output row (and for
// an out-of-range one, which is recorded).
template <bool Region>
__device__ uint64_t source_rows(const cugeo_geometry_cuda_cpp_gather_source& source) {
    return Region && !source.point ? source.zones.rows : source.points.rows;
}
template <bool Region>
__device__ uint64_t source_rows(const cugeo_geometry_cuda_cpp_export_geometry& source) { return source.rows; }
__host__ __device__ uint64_t source_slot(const cugeo_geometry_cuda_cpp_gather_source& source, uint64_t row) {
    return source.point ? source.points.operand_rows.slot(row) : source.zones.operand_rows.slot(row);
}
__host__ __device__ uint64_t source_slot(const cugeo_geometry_cuda_cpp_export_geometry&, uint64_t row) { return row; }
template <bool Region,class Selection,class Source>
__device__ bool locate(const Selection& s, uint64_t i,
                       const Source** source, uint64_t* row,
                       cugeo_geometry_cuda_cpp_gather_control* control) {
    const uint32_t index = s.source_of ? s.source_of[i] : 0u;
    *row = s.rows[i];
    if (index < s.source_count && *row == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) return false;
    if (index >= s.source_count ||
        *row >= source_rows<Region>(s.sources[index])) {
        atomicMin(reinterpret_cast<unsigned long long*>(
                      &control->invalid_position),
                  static_cast<unsigned long long>(i));
        return false;
    }
    *source = s.sources + index;
    *row = source_slot(**source, *row);
    return true;
}

// ORs each block's union of `value` into *target. Every thread of every
// block reaches the reduction (no early return).
__device__ void publish_mask(uint32_t value, uint32_t* target) {
    __shared__ typename AxesReduce::TempStorage storage;
    const auto block = AxesReduce(storage).Reduce(value, BitOr{});
    if (threadIdx.x == 0 && block) atomicOr(target, block);
    __syncthreads();
}

__global__ void __launch_bounds__(kBlock)
gather_points(cugeo_geometry_cuda_cpp_gather_selection s, double* coordinates,
              uint8_t* states, uint8_t* dimensions, int32_t* row_srid,
              cugeo_geometry_cuda_cpp_gather_control* control) {
    uint32_t axes = 0, present_axes = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < s.count; i += uint64_t(gridDim.x) * blockDim.x) {
        const cugeo_geometry_cuda_cpp_gather_source* source = nullptr;
        uint64_t row = 0;
        double* out = coordinates + 4 * i;
        const auto null_row = [&] {
            axes |= CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
            states[i] = CUGEO_GEOMETRY_CUDA_NULL;
            dimensions[i] = CUGEO_GEOMETRY_CUDA_XY;
            if (row_srid) row_srid[i] = 0;
            out[0] = out[1] = out[2] = out[3] = 0.0;
        };
        if (!locate<true>(s, i, &source, &row, control)) {
            null_row();
            continue;
        }
        if (!source->point) {
            const auto& z = source->zones;
            const auto state = z.states[row];
            if (state == CUGEO_GEOMETRY_CUDA_NULL) {
                null_row();
                continue;
            }
            if (z.families[row] != 1) {
                atomicMin(reinterpret_cast<unsigned long long*>(&control->non_point_position),
                          static_cast<unsigned long long>(i));
                null_row();
                continue;
            }
            states[i] = state;
            dimensions[i] = z.dimensions[row];
            if (row_srid) row_srid[i] = z.row_srid ? z.row_srid[row] : z.identity.srid;
            axes |= 1u << z.dimensions[row];
            present_axes |= 1u << z.dimensions[row];
            if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
                out[0] = out[1] = out[2] = out[3] = 0.0;
                continue;
            }
            // A NONEMPTY Point row holds one part of one one-vertex sequence.
            const double* in =
                z.coordinates + 4 * z.ring_coordinates[z.part_rings[z.row_parts[row]]];
            out[0] = in[0];
            out[1] = in[1];
            out[2] = in[2];
            out[3] = in[3];
            continue;
        }
        const auto& points = source->points;
        const double* in = points.coordinates + 4 * row;
        out[0] = in[0];
        out[1] = in[1];
        out[2] = in[2];
        out[3] = in[3];
        states[i] = points.states[row];
        dimensions[i] = points.dimensions[row];
        if (row_srid) row_srid[i] = states[i]==CUGEO_GEOMETRY_CUDA_NULL ? 0 : points.row_srid ? points.row_srid[row] : points.identity.srid;
        axes |= 1u << points.dimensions[row];
        if (points.states[row] != CUGEO_GEOMETRY_CUDA_NULL) present_axes |= 1u << points.dimensions[row];
    }
    publish_mask(axes, &control->axes_mask);
    publish_mask(present_axes, &control->present_axes);
}

__global__ void __launch_bounds__(kBlock)
count_regions(cugeo_geometry_cuda_cpp_gather_selection s, cugeo_geometry_cuda_cpp_gather_counts* counts,
              cugeo_geometry_cuda_cpp_gather_control* control, uint64_t* unique_count) {
    uint32_t family_mask = 0, axes = 0, present = 0, present_axes = 0, null_points = 0;
    const auto first = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (first == 0) {
        counts[s.count] = {0, 0, 0};
        if (unique_count && *unique_count && s.rows[*unique_count-1] == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW)
            --*unique_count;
    }
    for (uint64_t i = first; i < s.count; i += uint64_t(gridDim.x) * blockDim.x) {
        const cugeo_geometry_cuda_cpp_gather_source* source = nullptr;
        uint64_t row = 0;
        if (!locate<true>(s, i, &source, &row, control)) {
            counts[i] = {0, 0, 0};
            family_mask |= CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
            axes |= CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
            continue;
        }
        if (source->point) {
            const auto& p = source->points;
            const auto state = region_point_state(p, row);
            const uint64_t nonempty = state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
            counts[i] = {nonempty, nonempty, nonempty};
            if (nonempty && !(isfinite(p.coordinates[4 * row]) && isfinite(p.coordinates[4 * row + 1])))
                atomicMin(reinterpret_cast<unsigned long long*>(&control->nonfinite_position),
                          static_cast<unsigned long long>(i));
            // A NULL row is XY and takes its family after this pass, as a
            // decoder's NULL row does (geometry::null_family).
            if (state == CUGEO_GEOMETRY_CUDA_NULL) {
                null_points = 1;
                axes |= CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
                continue;
            }
            family_mask |= CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
            present |= CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
            axes |= 1u << p.dimensions[row];
            present_axes |= 0x11u << p.dimensions[row];
            continue;
        }
        const auto& z = source->zones;
        const auto p0 = z.row_parts[row], p1 = z.row_parts[row + 1];
        const auto r0 = z.part_rings[p0], r1 = z.part_rings[p1];
        counts[i] = {p1 - p0, r1 - r0,
                     z.ring_coordinates[r1] - z.ring_coordinates[r0]};
        family_mask |= family_bit(z.families[row]);
        if (z.states[row] != CUGEO_GEOMETRY_CUDA_NULL) {
            present |= family_bit(z.families[row]);
            present_axes |= (z.families[row] == 1 ? 0x11u : 1u) << z.dimensions[row];
        }
        axes |= 1u << z.dimensions[row];
    }
    publish_mask(family_mask, &control->family_mask);
    publish_mask(axes, &control->axes_mask);
    publish_mask(present, &control->present_families);
    publish_mask(present_axes, &control->present_axes);
    publish_mask(null_points, &control->null_points);
}

// The output row whose [bases[i].*field, bases[i + 1].*field) holds x.
template<class Counts>
__device__ uint64_t owner_row(const Counts* bases,
                              uint64_t count, uint64_t x,
                              uint64_t Counts::*field) {
    uint64_t low = 0, high = count;  // bases[count].*field > x
    while (low < high) {
        const auto middle = low + (high - low + 1) / 2;
        if (bases[middle].*field <= x) low = middle;
        else high = middle - 1;
    }
    return low;
}

// A row the count pass located: its source.
__device__ const cugeo_geometry_cuda_cpp_gather_source& source_of(const cugeo_geometry_cuda_cpp_gather_selection& s,
                                                    uint64_t i) {
    return s.sources[s.source_of ? s.source_of[i] : 0u];
}

// One thread per output part p < bases[s.count].parts, a bound read on the
// device: adds the ringless parts to control->empty_parts, one atomic per
// block. A part's owner row holds a part, so count_regions located it.
__global__ void __launch_bounds__(kBlock)
count_ringless(cugeo_geometry_cuda_cpp_gather_selection s, const cugeo_geometry_cuda_cpp_gather_counts* bases,
               cugeo_geometry_cuda_cpp_gather_control* control) {
    using Reduce = cub::BlockReduce<uint64_t, kBlock>;
    __shared__ typename Reduce::TempStorage storage;
    const auto parts = bases[s.count].parts;
    uint64_t ringless = 0;
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < parts;
         p += uint64_t(gridDim.x) * blockDim.x) {
        const auto i = owner_row(bases, s.count, p, &cugeo_geometry_cuda_cpp_gather_counts::parts);
        const auto& source = source_of(s, i);
        // A Point-layout row's one part holds its sequence.
        if (source.point) continue;
        const auto& z = source.zones;
        const auto part = z.row_parts[source_slot(source, s.rows[i])] + (p - bases[i].parts);
        ringless += cugeo_geometry_cuda::geometry::ringless_part(z.part_rings, part);
    }
    const auto block = Reduce(storage).Sum(ringless);
    if (threadIdx.x == 0 && block)
        atomicAdd(reinterpret_cast<unsigned long long*>(&control->empty_parts),
                  static_cast<unsigned long long>(block));
}

__device__ bool live_totals(cugeo_geometry_cuda_cpp_gather_counts& capacity,
                            const cugeo_geometry_cuda_cpp_gather_counts* live, uint32_t* fault) {
    if (!live) return true;
    const auto n = *live;
    if (n.parts > capacity.parts || n.rings > capacity.rings || n.vertices > capacity.vertices) {
        atomicCAS(fault, 0u, UINT32_MAX);
        return false;
    }
    capacity = n;
    return !*fault;
}

// Every row was validated by count_regions: rows are NULL or in range.
__global__ void __launch_bounds__(kBlock)
rebase_parts(cugeo_geometry_cuda_cpp_gather_selection s, const cugeo_geometry_cuda_cpp_gather_counts* bases,
             cugeo_geometry_cuda_cpp_gather_counts totals, cugeo_geometry_cuda_cpp_gather_rows rows,
             uint8_t null_family, uint64_t* row_parts, uint64_t* part_rings,
             const cugeo_geometry_cuda_cpp_gather_counts* live, uint32_t* fault) {
    const auto first = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto step = uint64_t(gridDim.x) * blockDim.x;
    if (!live_totals(totals, live, fault)) {
        for (uint64_t i = first; i <= s.count; i += step) {
            row_parts[i] = 0;
            if (i < s.count) { rows.states[i] = CUGEO_GEOMETRY_CUDA_NULL; rows.families[i] = 3; rows.dimensions[i] = CUGEO_GEOMETRY_CUDA_XY; }
            if (i < s.count && rows.source_families) rows.source_families[i] = 3;
        }
        if (!first) part_rings[0] = 0;
        return;
    }
    for (uint64_t i = first; i <= s.count; i += step) {
        row_parts[i] = bases[i].parts;
        if (i == s.count) continue;
        auto row = s.rows[i];
        if (row == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) {
            rows.states[i] = CUGEO_GEOMETRY_CUDA_NULL;
            rows.families[i] = 3;
            rows.dimensions[i] = CUGEO_GEOMETRY_CUDA_XY;
            if (rows.source_families) rows.source_families[i] = 3;
            if (rows.row_srid) rows.row_srid[i] = 0;
            continue;
        }
        const auto& source = source_of(s, i);
        row = source_slot(source, row);
        if (source.point) {
            const auto state = region_point_state(source.points, row);
            const bool null = state == CUGEO_GEOMETRY_CUDA_NULL;
            rows.states[i] = state;
            rows.families[i] = null ? null_family : 1;
            rows.dimensions[i] = null ? uint8_t{CUGEO_GEOMETRY_CUDA_XY} : source.points.dimensions[row];
            if (rows.source_families) rows.source_families[i] = rows.families[i];
            if (rows.row_srid) rows.row_srid[i] = null ? 0 : source.points.row_srid
                ? source.points.row_srid[row] : source.points.identity.srid;
            continue;
        }
        const auto& z = source.zones;
        rows.states[i] = z.states[row];
        rows.families[i] = z.families[row];
        rows.dimensions[i] = z.dimensions[row];
        if (rows.source_families)
            rows.source_families[i] = z.source_families ? z.source_families[row] : z.families[row];
        if (rows.row_srid) rows.row_srid[i] = z.states[row]==CUGEO_GEOMETRY_CUDA_NULL ? 0
            : z.row_srid ? z.row_srid[row] : z.identity.srid;
    }
    if (first == 0) part_rings[totals.parts] = totals.rings;
    for (uint64_t p = first; p < totals.parts; p += step) {
        const auto i = owner_row(bases, s.count, p, &cugeo_geometry_cuda_cpp_gather_counts::parts);
        const auto& source = source_of(s, i);
        if (source.point) {
            part_rings[p] = bases[i].rings;
            continue;
        }
        const auto& z = source.zones;
        const auto source_first = z.row_parts[source_slot(source, s.rows[i])];
        const auto part = source_first + (p - bases[i].parts);
        part_rings[p] = bases[i].rings +
                        (z.part_rings[part] - z.part_rings[source_first]);
    }
}

__global__ void __launch_bounds__(kBlock)
rebase_rings(cugeo_geometry_cuda_cpp_gather_selection s, const cugeo_geometry_cuda_cpp_gather_counts* bases,
             cugeo_geometry_cuda_cpp_gather_counts totals, uint64_t* ring_coordinates,
             const cugeo_geometry_cuda_cpp_gather_counts* live, uint32_t* fault) {
    const auto first = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (!live_totals(totals, live, fault)) {
        if (!first) ring_coordinates[0] = 0;
        return;
    }
    if (first == 0) ring_coordinates[totals.rings] = totals.vertices;
    for (uint64_t q = first; q < totals.rings; q += uint64_t(gridDim.x) * blockDim.x) {
        const auto i = owner_row(bases, s.count, q, &cugeo_geometry_cuda_cpp_gather_counts::rings);
        const auto& source = source_of(s, i);
        if (source.point) {
            ring_coordinates[q] = bases[i].vertices;
            continue;
        }
        const auto& z = source.zones;
        const auto source_first = z.part_rings[z.row_parts[source_slot(source, s.rows[i])]];
        const auto ring = source_first + (q - bases[i].rings);
        ring_coordinates[q] = bases[i].vertices +
                              (z.ring_coordinates[ring] - z.ring_coordinates[source_first]);
    }
}

// Batched coordinate copy: one buffer per output row (empty for NULL rows).
struct SourceVertices {
    cugeo_geometry_cuda_cpp_gather_selection s;
    const cugeo_geometry_cuda_cpp_gather_counts* bases;
    double* coordinates;
    const uint32_t* fault;
    __host__ __device__ const void* operator()(uint64_t i) const {
        if (fault && *fault) return coordinates;
        const auto logical_row = s.rows[i];
        if (logical_row == CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) return coordinates;
        const auto& source = s.sources[s.source_of ? s.source_of[i] : 0u];
        const auto row = source_slot(source, logical_row);
        if (source.point) return source.points.coordinates + 4 * row;
        const auto& z = source.zones;
        return z.coordinates + 4 * z.ring_coordinates[z.part_rings[z.row_parts[row]]];
    }
};
struct OutputVertices {
    const cugeo_geometry_cuda_cpp_gather_counts* bases;
    double* coordinates;
    const uint32_t* fault;
    __host__ __device__ void* operator()(uint64_t i) const {
        return fault && *fault ? coordinates : coordinates + 4 * bases[i].vertices;
    }
};
struct VertexBytes {
    const cugeo_geometry_cuda_cpp_gather_counts* bases;
    const uint32_t* fault;
    __host__ __device__ uint64_t operator()(uint64_t i) const {
        return fault && *fault ? 0 : 32 * (bases[i + 1].vertices - bases[i].vertices);
    }
};

template<class Source,class Output,class Sizes>
cudaError_t copy_batches(void* scratch,size_t& bytes,uint64_t count,
                         Source source,Output output,Sizes sizes,cudaStream_t stream) {
    const cuda::counting_iterator<uint64_t> rows{0};
    return cub::DeviceMemcpy::Batched(
        scratch,bytes,thrust::make_transform_iterator(rows,source),
        thrust::make_transform_iterator(rows,output),thrust::make_transform_iterator(rows,sizes),
        static_cast<cuda::std::int64_t>(count),stream);
}
cudaError_t copy_coordinates(void* scratch,size_t& bytes,const cugeo_geometry_cuda_cpp_gather_selection& s,
                             const cugeo_geometry_cuda_cpp_gather_counts* bases,double* coordinates,cudaStream_t stream,
                             const uint32_t* fault = nullptr) {
    return copy_batches(scratch,bytes,s.count,SourceVertices{s,bases,coordinates,fault},
                        OutputVertices{bases,coordinates,fault},VertexBytes{bases,fault},stream);
}

// Decoded MultiPoint members have finite XY from import/fill and row copies.
// Derived root Points can have NaN XY; preserve their NONEMPTY logical state
// when their WKB would otherwise denote EMPTY.
__device__ bool nan_point(const cugeo_geometry_cuda_cpp_export_geometry& g, uint64_t vertex) {
    return isnan(g.coordinates[4 * vertex]) && isnan(g.coordinates[4 * vertex + 1]);
}

__device__ uint64_t decoded_claims(const cugeo_geometry_cuda_cpp_export_geometry& g, uint64_t row,
                                  uint64_t output_start, uint64_t* claims) {
    if (g.states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) return 0;
    const auto family = g.kind == CUGEO_GEOMETRY_CUDA_POINT ? 1u : g.families[row];
    uint64_t n = 0;
    if (family == 1) {
        const auto vertex = g.kind == CUGEO_GEOMETRY_CUDA_POINT ? row : cugeo_geometry_cuda_export_wkb::extent(g, row).v0;
        if (nan_point(g, vertex)) {
            if (claims) claims[0] = output_start;
            n = 1;
        }
    }
    return n;
}

__global__ void count_wkb(cugeo_geometry_cuda_cpp_wkb_gather_selection s,cugeo_geometry_cuda_cpp_wkb_gather_counts* counts,
                          cugeo_geometry_cuda_cpp_wkb_gather_control* control) {
    const uint64_t first=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (!first) counts[s.count]={};
    cugeo_geometry_cuda_cpp_wkb_summary summary{};
    for (uint64_t i=first;i<s.count;i+=uint64_t(gridDim.x)*blockDim.x) {
        const cugeo_geometry_cuda_cpp_export_geometry* source=nullptr;uint64_t row=0;
        counts[i]={};
        if (!locate<false>(s,i,&source,&row,&control->selection) || source->states[row]==CUGEO_GEOMETRY_CUDA_NULL) {
            summary.axes_mask|=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;continue;
        }
        if (source->kind==CUGEO_GEOMETRY_CUDA_WKB) {
            const auto facts=private_wkb_row(source->wkb,row,source->srid);
            add_wkb_summary(summary,facts.summary);
            if (facts.malformed) atomicExch(&control->facts.malformed,1u);
            if (facts.crs_mismatch) atomicExch(&control->facts.crs_mismatch,1u);
            const auto& wkb = source->wkb;
            const auto start=uint64_t(wkb.offsets[row]),end=uint64_t(wkb.offsets[row+1]);
            counts[i]={end-start,cugeo_geometry_cuda_cpp_wkb_claim_begin(wkb,end)-cugeo_geometry_cuda_cpp_wkb_claim_begin(wkb,start),0,0};
        } else {
            // EWKB with no embedded SRID retains ringless members of EMPTY
            // Multi rows; the common SRID belongs to the output identity.
            const cugeo_geometry_cuda_cpp_export_wkb options{1,0,8,0};
            add_wkb_summary(summary,cugeo_geometry_cuda_export_wkb::lossless_summary(*source,row));
            auto& c = counts[i];
            c.bytes = cugeo_geometry_cuda_export_wkb::wkb_size<true>(*source,row,source->states[row],options,
                                                       &control->selection.serialization_failure);
            summary.max_row_bytes=summary.max_row_bytes>c.bytes ? summary.max_row_bytes : c.bytes;
            c.exceptions = decoded_claims(*source,row,0,nullptr);
            if (source->kind != CUGEO_GEOMETRY_CUDA_POINT) {
                const auto e = cugeo_geometry_cuda_export_wkb::extent(*source,row);
                c.rings = e.r1-e.r0;
                c.vertices = e.v1-e.v0;
            }
        }
    }
    publish_wkb_summary(summary,&control->facts.summary);
}

// Copies root facts and rebases payload-relative sparse headers. Decoded
// rows use the export owner's header writer and a parallel vertex pass.
__global__ void fill_wkb(cugeo_geometry_cuda_cpp_wkb_gather_selection s,const cugeo_geometry_cuda_cpp_wkb_gather_counts* bases,
                        cugeo_geometry_cuda_cpp_wkb_view out,uint8_t* source_families,uint64_t* ring_bytes) {
    const uint64_t first=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t step=uint64_t(gridDim.x)*blockDim.x;
    for (uint64_t i=first;i<=s.count;i+=step) {
        const_cast<int64_t*>(out.offsets)[i]=int64_t(bases[i].bytes);
        if (i==s.count) continue;
        const auto row=s.rows[i];
        uint8_t state=CUGEO_GEOMETRY_CUDA_NULL,axes=CUGEO_GEOMETRY_CUDA_XY,family=0,source_family=0;
        int32_t label=0;
        if (row!=CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) {
            const auto& source=s.sources[s.source_of ? s.source_of[i] : 0u];
            state=source.states[row];
            if (state != CUGEO_GEOMETRY_CUDA_NULL) {
                label=source.row_srid ? source.row_srid[row] : source.srid;
                axes=source.dimensions[row];
                family=source.kind==CUGEO_GEOMETRY_CUDA_POINT ? 1 : source.families[row];
                source_family=source.source_families ? source.source_families[row] : family;
                if (source.kind!=CUGEO_GEOMETRY_CUDA_WKB) {
                    const auto begin = source.kind == CUGEO_GEOMETRY_CUDA_POINT ? 0 : cugeo_geometry_cuda_export_wkb::extent(source,row).r0;
                    cugeo_geometry_cuda_export_wkb::write_row<true>(source,row,state,{1,0,8,0},bases[i].bytes,
                        const_cast<uint8_t*>(out.payload),ring_bytes ? ring_bytes+bases[i].rings : nullptr,begin);
                    if (bases[i+1].exceptions != bases[i].exceptions)
                        decoded_claims(source,row,bases[i].bytes,
                                       const_cast<uint64_t*>(out.nan_points)+bases[i].exceptions);
                }
            }
        }
        const_cast<uint8_t*>(out.states)[i]=state;
        const_cast<uint8_t*>(out.dimensions)[i]=axes;
        const_cast<uint8_t*>(out.families)[i]=family;
        if (source_families) source_families[i]=source_family;
        if (out.row_srid) const_cast<int32_t*>(out.row_srid)[i]=label;
    }
    for (uint64_t k=first;k<out.nan_points_bytes/8;k+=step) {
        const auto i=owner_row(bases,s.count,k,&cugeo_geometry_cuda_cpp_wkb_gather_counts::exceptions);
        const auto& source=s.sources[s.source_of ? s.source_of[i] : 0u];
        if (source.kind!=CUGEO_GEOMETRY_CUDA_WKB) continue;
        const auto& wkb=source.wkb;
        const auto start=uint64_t(wkb.offsets[s.rows[i]]);
        const auto index=cugeo_geometry_cuda_cpp_wkb_claim_begin(wkb,start)+(k-bases[i].exceptions);
        const_cast<uint64_t*>(out.nan_points)[k]=bases[i].bytes+(wkb.nan_points[index]-start);
    }
}

__global__ void fill_decoded_vertices(cugeo_geometry_cuda_cpp_wkb_gather_selection s,
                                     const cugeo_geometry_cuda_cpp_wkb_gather_counts* bases,
                                     uint64_t vertices,const uint64_t* ring_bytes,uint8_t* out) {
    for (uint64_t k=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;k<vertices;
         k+=uint64_t(gridDim.x)*blockDim.x) {
        const auto i=owner_row(bases,s.count,k,&cugeo_geometry_cuda_cpp_wkb_gather_counts::vertices);
        const auto& source=s.sources[s.source_of ? s.source_of[i] : 0u];
        const auto e=cugeo_geometry_cuda_export_wkb::extent(source,s.rows[i]);
        const auto vertex=e.v0+(k-bases[i].vertices);
        cugeo_geometry_cuda_export_wkb::write_vertex(source,e.r0,e.r1,vertex,ring_bytes+bases[i].rings,out,false);
    }
}

struct WkbSource {
    cugeo_geometry_cuda_cpp_wkb_gather_selection selection;
    __host__ __device__ const void* operator()(uint64_t i) const {
        const auto row=selection.rows[i];
        if (row==CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) return selection.sources;
        const auto& source=selection.sources[selection.source_of ? selection.source_of[i] : 0u];
        if (source.kind!=CUGEO_GEOMETRY_CUDA_WKB || source.states[row]==CUGEO_GEOMETRY_CUDA_NULL || !source.wkb.payload) return selection.sources;
        return source.wkb.payload+source.wkb.offsets[row];
    }
};
struct WkbOutput {
    const cugeo_geometry_cuda_cpp_wkb_gather_counts* bases;
    const uint8_t* payload;
    __host__ __device__ void* operator()(uint64_t i) const {
        return const_cast<uint8_t*>(payload ? payload+bases[i].bytes : nullptr);
    }
};
struct WkbBytes {
    cugeo_geometry_cuda_cpp_wkb_gather_selection selection;
    const cugeo_geometry_cuda_cpp_wkb_gather_counts* bases;
    __host__ __device__ uint64_t operator()(uint64_t i) const {
        const auto& source=selection.sources[selection.source_of ? selection.source_of[i] : 0u];
        return source.kind!=CUGEO_GEOMETRY_CUDA_WKB ? 0 : bases[i+1].bytes-bases[i].bytes;
    }
};

unsigned blocks(uint64_t n) { return cugeo_geometry_cuda_cpp_gather_blocks(n); }

template <class Kernel>
int ready(Kernel kernel) {
    cudaFuncAttributes attributes{};
    const auto status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) return int(status);
    return attributes.localSizeBytes ? int(cudaErrorNotSupported) : 0;
}

int reset_control(cugeo_geometry_cuda_cpp_gather_control* control, cudaStream_t stream) {
    constexpr auto positions = offsetof(cugeo_geometry_cuda_cpp_gather_control, family_mask);
    static_assert(offsetof(cugeo_geometry_cuda_cpp_gather_control, invalid_position) == 0 &&
                      positions == 3 * sizeof(uint64_t),
                  "the UINT64_MAX positions lead the gather control record");
    auto* const bytes = reinterpret_cast<unsigned char*>(control);
    const auto status = cudaMemsetAsync(bytes, 0xff, positions, stream);
    if (status != cudaSuccess) return int(status);
    return int(cudaMemsetAsync(bytes + positions, 0, sizeof(*control) - positions, stream));
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_geometry_gather_ready() {
    for (const int status : {ready(gather_points), ready(count_regions),
                             ready(count_ringless), ready(rebase_parts), ready(rebase_rings)})
        if (status) return status;
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_gather_points(
    cugeo_geometry_cuda_cpp_gather_selection selection, double* coordinates, uint8_t* states,
    uint8_t* dimensions, int32_t* row_srid, cugeo_geometry_cuda_cpp_gather_control* control, void* stream,
    uint64_t* launches) {
    if (!control || !selection.sources ||
        (selection.count && (!selection.rows || !coordinates || !states || !dimensions)))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    if (const auto status = reset_control(control, s)) return status;
    if (!selection.count) return 0;
    gather_points<<<blocks(selection.count), kBlock, 0, s>>>(
        selection, coordinates, states, dimensions, row_srid, control);
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_gather_region_counts(
    cugeo_geometry_cuda_cpp_gather_selection selection, cugeo_geometry_cuda_cpp_gather_counts* counts,
    cugeo_geometry_cuda_cpp_gather_control* control, void* stream, uint64_t* launches, uint64_t* unique_count) {
    if (!control || !counts || !selection.sources || (selection.count && !selection.rows))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    if (const auto status = reset_control(control, s)) return status;
    count_regions<<<blocks(selection.count), kBlock, 0, s>>>(selection, counts, control, unique_count);
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_gather_region_scratch(
    cugeo_geometry_cuda_cpp_gather_selection selection, uint64_t* bytes, void* stream) {
    if (!bytes || selection.count >= CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT)
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    size_t scan = 0, copy = 0;
    // int64_t(count + 1) fixes NumItemsT; cugeo_geometry_cuda_cpp_gather_region_scan uses
    // the identical cast so the launch's temp-storage request matches.
    auto status = cub::DeviceScan::ExclusiveScan(
        nullptr, scan, static_cast<cugeo_geometry_cuda_cpp_gather_counts*>(nullptr),
        static_cast<cugeo_geometry_cuda_cpp_gather_counts*>(nullptr), CountsSum{},
        cugeo_geometry_cuda_cpp_gather_counts{0, 0, 0}, int64_t(selection.count + 1), s);
    if (status != cudaSuccess) return int(status);
    if (selection.count) {
        status = copy_coordinates(nullptr, copy, selection, nullptr, nullptr, s);
        if (status != cudaSuccess) return int(status);
    }
    *bytes = std::max(scan, copy);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_gather_region_scan(
    cugeo_geometry_cuda_cpp_gather_counts* counts, uint64_t count, void* scratch,
    uint64_t scratch_bytes, void* stream, uint64_t* primitive_calls) {
    if (count >= CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT) return cudaErrorInvalidValue;
    size_t bytes = scratch_bytes;
    const auto status = cub::DeviceScan::ExclusiveScan(
        scratch, bytes, counts, counts, CountsSum{}, cugeo_geometry_cuda_cpp_gather_counts{0, 0, 0},
        int64_t(count + 1), static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess) ++*primitive_calls;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_gather_region_empty_parts(
    cugeo_geometry_cuda_cpp_gather_selection selection, const cugeo_geometry_cuda_cpp_gather_counts* bases,
    uint64_t parts_bound, cugeo_geometry_cuda_cpp_gather_control* control, void* stream,
    uint64_t* launches) {
    if (!bases || !control || !selection.sources || (selection.count && !selection.rows))
        return cudaErrorInvalidValue;
    if (!parts_bound) return 0;
    count_ringless<<<blocks(parts_bound), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        selection, bases, control);
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_gather_region_fill(
    cugeo_geometry_cuda_cpp_gather_selection selection, const cugeo_geometry_cuda_cpp_gather_counts* bases,
    cugeo_geometry_cuda_cpp_gather_counts totals, cugeo_geometry_cuda_cpp_gather_rows rows, uint8_t null_family, uint64_t* row_parts,
    uint64_t* part_rings, uint64_t* ring_coordinates, double* coordinates, void* scratch,
    uint64_t scratch_bytes, void* stream, uint64_t* launches,
    uint64_t* primitive_calls, const cugeo_geometry_cuda_cpp_gather_counts* device_totals,
    uint32_t* fault) {
    if (null_family < 1 || null_family > 6 || (device_totals && !fault) || !bases || !row_parts || !part_rings || !ring_coordinates ||
        (totals.vertices && !coordinates) ||
        (selection.count && (!rows.states || !rows.families || !rows.dimensions)))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    rebase_parts<<<blocks(std::max(selection.count + 1, totals.parts)), kBlock, 0, s>>>(
        selection, bases, totals, rows, null_family, row_parts, part_rings, device_totals, fault);
    ++*launches;
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    rebase_rings<<<blocks(totals.rings), kBlock, 0, s>>>(selection, bases, totals,
                                                          ring_coordinates, device_totals, fault);
    ++*launches;
    status = cudaGetLastError();
    if (status != cudaSuccess || !totals.vertices) return int(status);
    size_t bytes = scratch_bytes;
    status = copy_coordinates(scratch, bytes, selection, bases, coordinates, s, fault);
    if (status == cudaSuccess) ++*primitive_calls;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_wkb_gather_scratch(cugeo_geometry_cuda_cpp_wkb_gather_selection s,uint64_t* bytes,void* stream) {
    const auto cuda_stream=static_cast<cudaStream_t>(stream);
    size_t scan=0,copy=0;
    auto status=cub::DeviceScan::ExclusiveScan(nullptr,scan,
        static_cast<cugeo_geometry_cuda_cpp_wkb_gather_counts*>(nullptr),static_cast<cugeo_geometry_cuda_cpp_wkb_gather_counts*>(nullptr),
        cugeo_geometry_cuda_cpp_wkb_gather_sum{},cugeo_geometry_cuda_cpp_wkb_gather_counts{0,0},int64_t(s.count+1),cuda_stream);
    if (status!=cudaSuccess) return status;
    if (s.count) status=copy_batches(nullptr,copy,s.count,WkbSource{s},WkbOutput{nullptr,nullptr},WkbBytes{s,nullptr},cuda_stream);
    *bytes=std::max(scan,copy);return status;
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_gather_counts_scan(cugeo_geometry_cuda_cpp_wkb_gather_selection s,
    cugeo_geometry_cuda_cpp_wkb_gather_counts* counts,cugeo_geometry_cuda_cpp_wkb_gather_control* control,
    void* scratch,uint64_t scratch_bytes,void* stream,uint64_t* launches,uint64_t* primitives) {
    const auto cuda_stream=static_cast<cudaStream_t>(stream);
    if (const auto status=reset_control(&control->selection,cuda_stream)) return status;
    if (const auto status=cudaMemsetAsync(&control->facts,0,sizeof(control->facts),cuda_stream)) return status;
    constexpr decltype(&count_wkb) variants[]={count_wkb};
    static cugeo_geometry_cuda::fragments::KernelResidency<decltype(&count_wkb),1> residency(variants,kBlock);
    decltype(residency)::Launch launch;
    if (const auto error=residency.launch(launch)) return error;
    launch.kernel<<<residency.grid(launch,s.count),kBlock,0,cuda_stream>>>(s,counts,control);
    ++*launches;
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    size_t bytes=scratch_bytes;
    status=cub::DeviceScan::ExclusiveScan(scratch,bytes,counts,counts,cugeo_geometry_cuda_cpp_wkb_gather_sum{},
        cugeo_geometry_cuda_cpp_wkb_gather_counts{0,0},int64_t(s.count+1),cuda_stream);
    if (status==cudaSuccess) ++*primitives;
    return status;
}
extern "C" int cugeo_geometry_cuda_cpp_wkb_gather_fill(cugeo_geometry_cuda_cpp_wkb_gather_selection s,
    const cugeo_geometry_cuda_cpp_wkb_gather_counts* bases,cugeo_geometry_cuda_cpp_wkb_view out,uint8_t* source_families,
    uint64_t* ring_bytes,uint64_t vertices,void* scratch,uint64_t scratch_bytes,void* stream,uint64_t* launches,uint64_t* primitives) {
    const auto cuda_stream=static_cast<cudaStream_t>(stream);
    const auto work=std::max(s.count+1,out.nan_points_bytes/8);
    constexpr decltype(&fill_wkb) variants[]={fill_wkb};
    static cugeo_geometry_cuda::fragments::KernelResidency<decltype(&fill_wkb),1> residency(variants,kBlock);
    decltype(residency)::Launch launch;
    if (const auto error=residency.launch(launch)) return error;
    launch.kernel<<<residency.grid(launch,work),kBlock,0,cuda_stream>>>(s,bases,out,source_families,ring_bytes);
    ++*launches;
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    if (vertices) {
        constexpr decltype(&fill_decoded_vertices) vertex_variants[]={fill_decoded_vertices};
        static cugeo_geometry_cuda::fragments::KernelResidency<decltype(&fill_decoded_vertices),1>
            vertex_residency(vertex_variants,kBlock);
        decltype(vertex_residency)::Launch vertex_launch;
        if (const auto error=vertex_residency.launch(vertex_launch)) return error;
        vertex_launch.kernel<<<vertex_residency.grid(vertex_launch,vertices),kBlock,0,cuda_stream>>>(
            s,bases,vertices,ring_bytes,const_cast<uint8_t*>(out.payload));
        ++*launches;
        if (const auto error=cudaGetLastError()) return error;
    }
    if (!s.count || !out.payload_bytes) return status;
    size_t bytes=scratch_bytes;
    status=copy_batches(scratch,bytes,s.count,WkbSource{s},WkbOutput{bases,out.payload},WkbBytes{s,bases},cuda_stream);
    if (status==cudaSuccess) ++*primitives;
    return status;
}
