// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the box facts reduction over prepared region-pair rows.
// Does not own: the selection that reads the facts (index/selection.h).
#include "region_pair_facts.h"
#include "region_pair_reach.cuh"

#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>

#include <cmath>

namespace {

using cugeo_geometry_cuda::geometry::Box;
using Facts = cugeo_geometry_cuda_region_pair_box_facts;

// The facts with binary32 bounds, as the prepared boxes are, so a combine
// runs no binary64 operation; the bounds are exact in binary64. Every field
// is a minimum, a maximum or an integer count, so the reduction's value does
// not depend on CUB's order; a zero bound may come out as either zero.
struct Bounds32 {
    float xmin, ymin, xmax, ymax;
    uint64_t rows, clamped;
};

constexpr Bounds32 kNone{INFINITY, INFINITY, -INFINITY, -INFINITY, 0, 0};

struct RowFacts {
    cugeo_geometry_cuda_prepared_view view;
    uint64_t first;
    __device__ Bounds32 operator()(uint64_t i) const {
        const auto row = first + i;
        const auto b = static_cast<const Box*>(view.bounds)[row];
        if (view.regions.states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY || !cugeo_geometry_cuda::geometry::present(b))
            return kNone;
        return {b.xmin, b.ymin, b.xmax, b.ymax, 1, cugeo_geometry_cuda::distance::clamped(b) ? 1u : 0u};
    }
};

struct Combine {
    __device__ Bounds32 operator()(const Bounds32& a, const Bounds32& b) const {
        return {fminf(a.xmin, b.xmin), fminf(a.ymin, b.ymin), fmaxf(a.xmax, b.xmax),
                fmaxf(a.ymax, b.ymax), a.rows + b.rows, a.clamped + b.clamped};
    }
};

struct Written {
    __device__ Facts operator()(const Bounds32& p) const {
        return {p.xmin, p.ymin, p.xmax, p.ymax, p.rows, p.clamped};
    }
};

}  // namespace

namespace cugeo_geometry_cuda::region_pair {

cudaError_t box_facts(const cugeo_geometry_cuda_prepared_view& view, uint64_t first, uint64_t count,
                      Facts* facts, void* scratch, size_t& scratch_bytes, cudaStream_t stream) {
    const auto rows =
        cuda::transform_iterator(cuda::counting_iterator<uint64_t>{0}, RowFacts{view, first});
    return cub::DeviceReduce::Reduce(scratch, scratch_bytes, rows,
                                     cuda::transform_output_iterator(facts, Written{}), count,
                                     Combine{}, kNone, stream);
}

}  // namespace cugeo_geometry_cuda::region_pair

extern "C" int cugeo_geometry_cuda_cpp_region_pair_box_facts(const cugeo_geometry_cuda_prepared_view* view, uint64_t first,
                                               uint64_t count, Facts* facts, void* scratch,
                                               size_t* scratch_bytes, void* stream) {
    if (!view || !scratch_bytes || (scratch && !facts) || first > view->regions.rows ||
        count > view->regions.rows - first)
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    return int(cugeo_geometry_cuda::region_pair::box_facts(*view, first, count, facts, scratch, *scratch_bytes,
                                             static_cast<cudaStream_t>(stream)));
}
